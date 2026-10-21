"""CPU-only checks: python -m unittest discover -s test/manual -p test_bench_serving_usage.py."""

import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang import bench_serving as bench
from sglang.benchmark.datasets.openai_dataset import sample_openai_requests


class SyntheticResponse:
    status = 200

    def __init__(self, usage=True, reasoning="reasoning_content"):
        self.now = 100.0
        self.usage = {"prompt_tokens": 13, "completion_tokens": 7} if usage else None
        self.reasoning = reasoning
        self.content = self.events()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def post(self, **kwargs):
        self.url = kwargs["url"]
        self.payload = kwargs["json"]
        self.headers = kwargs["headers"]
        return self

    async def json(self):
        self.now = 105.0
        return {"choices": [{"message": {"content": "answer"}}], "usage": self.usage}

    async def events(self):
        yield b"event: orchestration.delta\n"
        for arrival, delta in [
            (101.0, {self.reasoning: "think several tokens"}),
            (101.5, {"content": ""}),
            (102.0, {"content": "answer several tokens"}),
            (103.0, {"content": " more"}),
        ]:
            self.now = arrival
            yield ("data:" + json.dumps({"choices": [{"delta": delta}]})).encode()
        self.now = 108.0
        yield ("data: " + json.dumps({"choices": [], "usage": self.usage})).encode()
        self.now = 109.0
        yield b"data: [DONE]"


class SyntheticResponsesAPI(SyntheticResponse):
    def __init__(self, usage=True, status="completed", reason=None, terminal=True,
                 reasoning="response.reasoning_text.delta"):
        super().__init__(usage=usage)
        self.final = {
            "status": status,
            "incomplete_details": {"reason": reason} if reason else None,
            "usage": {
                "input_tokens": 13,
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 4},
            } if usage else None,
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "answer more"}
            ]}],
        }
        self.terminal = terminal
        self.reasoning = reasoning

    async def json(self):
        self.now = 109.0
        return self.final

    async def events(self):
        for arrival, event in [
            (100.5, {"type": "response.created"}),
            (101.0, {"type": self.reasoning, "delta": "think"}),
            (101.5, {"type": "response.output_text.delta", "delta": ""}),
            (102.0, {"type": "response.output_text.delta", "delta": "answer"}),
            (103.0, {"type": "response.output_text.delta", "delta": " more"}),
            (104.0, {"type": "response.output_text.done", "text": "answer more"}),
        ]:
            self.now = arrival
            yield f"event: {event['type']}\n".encode()
            yield ("data: " + json.dumps(event) + "\n").encode()
            yield b"\n"
        if self.terminal:
            self.now = 109.0
            yield ("data: " + json.dumps({
                "type": "response." + self.final["status"], "response": self.final
            })).encode()


class TestTokenizerFreeBenchmark(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            skip_tokenizer=True, disable_stream=False, disable_ignore_eos=True,
            azureml_model_group="test-group", header=["x-test=value"],
        )
        self.input = bench.RequestFuncInput(
            prompt=[{"role": "user", "content": "hello"}],
            api_url="http://example/v1/chat/completions", prompt_len=None,
            output_len=99, model="unknown-model", lora_name=None,
            image_data=None, extra_request_body={},
        )
        self.addCleanup(patch.stopall)
        patch.object(bench, "args", self.args, create=True).start()
        provider = Mock()
        provider.get_token.return_value = "azure-token"
        patch.object(bench, "_get_azure_token_provider", return_value=provider).start()

    def request(self, response):
        with patch.object(bench, "_create_bench_client_session", return_value=response), patch.object(
            bench.time, "perf_counter", side_effect=lambda: response.now
        ):
            output = asyncio.run(bench.async_request_openai_chat_completions(self.input))
        self.assertTrue(output.success, output.error)
        self.assertEqual(response.payload["messages"], self.input.prompt)
        self.assertEqual(response.headers["Authorization"], "Bearer azure-token")
        self.assertEqual(response.headers["azureml-model-group"], "test-group")
        return output

    def test_streaming_timing_and_usage(self):
        for reasoning in ("reasoning_content", "reasoning"):
            response = SyntheticResponse(reasoning=reasoning)
            output = self.request(response)
            self.assertEqual(response.payload["stream_options"], {"include_usage": True})
            self.assertNotIn("ignore_eos", response.payload)
            self.assertEqual((output.prompt_len, output.output_len), (13, 7))
            self.assertEqual(output.ttft, 1)
            self.assertEqual(output.itl, [1, 1])
            self.assertEqual(output.last_content_arrival, 103)
            self.assertEqual(output.latency, 9)
            self.assertAlmostEqual(output.average_inter_token_latency, 2 / 6)
            metrics = bench.calculate_usage_metrics([output], 10)
            self.assertEqual(metrics["input_throughput"], 1.3)
            self.assertEqual(metrics["output_throughput"], 0.7)
            self.assertEqual(metrics["total_throughput"], 2)
            self.assertEqual(metrics["average_inter_chunk_latency_ms"], 1000)
            self.assertAlmostEqual(
                metrics["average_per_request_inter_token_latency_ms"], 2000 / 6
            )
            self.assertEqual(metrics["average_input_tokens"], 13)
            self.assertEqual(metrics["p50_output_tokens"], 7)
            for percentile in (50, 75, 90, 95, 99):
                self.assertIn(f"p{percentile}_ttft_ms", metrics)

    def test_missing_zero_partial_and_failed_usage(self):
        missing = self.request(SyntheticResponse(usage=False))
        self.assertIsNone(missing.output_len)
        self.assertIsNone(missing.prompt_len)
        self.assertIsNone(missing.average_inter_token_latency)
        known = self.request(SyntheticResponse())
        metrics = bench.calculate_usage_metrics([known, missing], 10)
        self.assertIsNone(metrics["total_throughput"])
        self.assertIsNone(metrics["output_throughput"])
        self.assertEqual(metrics["output_usage_coverage"], 0.5)
        known.completion_tokens = 0
        known.prompt_tokens = 0
        failed = bench.RequestFuncOutput(prompt_tokens=100, completion_tokens=100)
        metrics = bench.calculate_usage_metrics([known, failed], 10)
        self.assertEqual(metrics["total_throughput"], 0)
        self.assertEqual(metrics["output_usage_coverage"], 1)
        self.assertIsNone(
            metrics["average_per_request_inter_token_latency_ms"]
        )
        known.completion_tokens = 1
        self.assertIsNone(known.average_inter_token_latency)
        known.prompt_tokens = None
        metrics = bench.calculate_usage_metrics([known], 10)
        self.assertEqual(metrics["output_throughput"], 0.1)
        self.assertIsNone(metrics["input_throughput"])
        self.assertIsNone(metrics["total_throughput"])
        self.assertIsNone(
            bench.calculate_usage_metrics([], 10)["average_e2e_latency_ms"]
        )

    def test_readable_console_summary_preserves_json_precision(self):
        known = self.request(SyntheticResponse())
        missing = self.request(SyntheticResponse(usage=False))
        with tempfile.TemporaryDirectory() as directory:
            self.args.__dict__.update(
                backend="sglang-oai-chat", dataset_name="openai", model="test-model",
                request_rate=1, max_concurrency=None, output_details=False,
                output_file=str(Path(directory) / "result.jsonl"),
            )
            for outputs in ([known], [known, missing], []):
                console = io.StringIO()
                with redirect_stdout(console):
                    result = bench.report_usage_metrics(outputs, 9.123456789)
                text = console.getvalue()
                for title in (
                    "Run Summary", "Throughput", "Token Usage (server reported)",
                    "Input Tokens", "Output Tokens", "End-to-End Latency (ms)",
                    "Time to First Token (ms)", "Per-Request Inter-Token Latency (ms)",
                    "Inter-Chunk Latency (ms)", "Configuration",
                ):
                    self.assertIn(f" {title} ".center(80, "-"), text)
                duration_line = next(line for line in text.splitlines()
                                     if line.startswith("Benchmark duration (s):"))
                self.assertEqual(duration_line[65:].strip(), "9.12")
                throughput_line = next(line for line in text.splitlines()
                                       if line.startswith("Output throughput (tok/s):"))
                self.assertEqual(throughput_line[65:].strip(),
                                 "0.77" if len(outputs) == 1 else "unavailable")
                self.assertIn("100.00%" if outputs else "unavailable", text)
                self.assertNotIn("9.123456789", text)
                saved = json.loads(Path(self.args.output_file).read_text().splitlines()[-1])
                self.assertEqual(saved["duration"], 9.123456789)
                self.assertEqual(saved["output_throughput"], result["output_throughput"])
                self.assertIn("per_request_inter_token_latency_definition", saved)

    def test_overrides_nonstreaming_and_tokenizer_enabled(self):
        self.input.extra_request_body = {"stream_options": {"include_usage": False}}
        response = SyntheticResponse(usage=False)
        self.request(response)
        self.assertEqual(response.payload["stream_options"], {"include_usage": False})
        self.input.extra_request_body = {"stream": False}
        output = self.request(SyntheticResponse())
        self.assertEqual((output.prompt_tokens, output.completion_tokens), (13, 7))
        self.assertEqual(output.ttft, 5)
        self.assertEqual(output.itl, [])
        self.assertEqual(output.average_inter_token_latency, 0)
        self.assertIsNone(
            self.request(SyntheticResponse(usage=False)).average_inter_token_latency
        )
        self.input.extra_request_body = {}
        self.args.skip_tokenizer = False
        self.input.prompt_len = 4
        output = self.request(SyntheticResponse(usage=False))
        self.assertEqual(output.output_len, 99)  # Existing tokenizer-enabled fallback.
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2, 3]
        row = bench.DatasetRow(prompt="hello", prompt_len=4, output_len=99)
        metrics, lengths = bench.calculate_metrics([row], [output], 10, tokenizer, "sglang-oai-chat")
        self.assertEqual(lengths, [99])
        self.assertEqual(metrics.total_input, 4)
        self.assertEqual(metrics.total_output_retokenized, 3)

    def test_dataset_and_full_run(self, responses=False):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            dataset = Path(directory) / "data.jsonl"
            messages = [{"role": "system", "content": "instruction"}, *self.input.prompt]
            dataset.write_text(json.dumps({"messages": messages, "max_completion_tokens": 17, "tools": []}) + "\n")
            rows = sample_openai_requests(str(dataset), 1, None)
            self.assertEqual(rows[0].prompt, messages)
            self.assertIsNone(rows[0].prompt_len)
            self.assertEqual(rows[0].output_len, 17)
            tokenizer = Mock()
            tokenizer.apply_chat_template.return_value = [1, 2]
            tokenizer.encode.return_value = [3]
            self.assertEqual(sample_openai_requests(str(dataset), 1, tokenizer)[0].prompt_len, 3)
            self.args.__dict__.update(
                backend="openai-responses" if responses else "sglang-oai-chat",
                dataset_name="openai", dataset_path=str(dataset),
                model="unknown-model", tokenizer=None, seed=1, extra_request_body=None,
                port=None, base_url="http://example", ready_check_timeout_sec=0,
                lora_request_distribution="uniform", lora_name=None, lora_zipf_alpha=2,
                num_prompts=1, sharegpt_output_len=None, request_rate=float("inf"),
                disable_tqdm=True, profile=False, pd_separated=False, warmup_requests=0,
                output_file=str(Path(directory) / "result.jsonl"), output_details=True,
            )
            response = SyntheticResponsesAPI() if responses else SyntheticResponse()
            calculate = bench.calculate_usage_metrics

            def slow_reporting(outputs, duration):
                response.now += 100
                return calculate(outputs, duration)

            with patch.object(bench, "get_tokenizer", side_effect=AssertionError("tokenizer loaded")), patch.object(
                bench, "check_chat_template", side_effect=AssertionError("template loaded")
            ), patch.object(bench.requests, "get", side_effect=AssertionError("server info fetched")), patch.object(
                bench, "_create_bench_client_session", return_value=response
            ), patch.object(bench.time, "perf_counter", side_effect=lambda: response.now), patch.object(
                bench.time, "sleep"
            ), patch.object(
                bench, "calculate_usage_metrics", side_effect=slow_reporting
            ), patch.object(bench, "set_ulimit"):
                result = bench.run_benchmark(self.args)
            saved = json.loads(Path(self.args.output_file).read_text())
            self.assertEqual(result, saved)
            self.assertEqual(result["duration"], 9)
            self.assertEqual(result["input_lens"], [13])
            self.assertEqual(result["output_lens"], [7])
            self.assertEqual(result["inter_chunk_latencies"], [[1, 1]])
            self.assertEqual(result["per_request_inter_token_latencies"], [2 / 6])
            self.assertNotIn("mean_itl_ms", result)
            self.assertNotIn("total_output_tokens_retokenized", result)
            self.assertEqual(result["reasoning_tokens"], [4 if responses else None])
            self.assertEqual(response.url, "http://example/v1/" + (
                "responses" if responses else "chat/completions"
            ))

    def test_responses_full_run(self):
        self.test_dataset_and_full_run(responses=True)

    def test_mode_rejects_incompatible_dataset(self):
        self.args.dataset_name = "random"
        self.args.backend = "sglang-oai-chat"
        with self.assertRaisesRegex(ValueError, "requires --dataset-name openai"):
            bench.run_benchmark(self.args)

    def test_chat_reasoning_usage_is_already_in_total(self):
        for stream in (True, False):
            self.args.disable_stream = not stream
            response = SyntheticResponse()
            response.usage["completion_tokens_details"] = {"reasoning_tokens": 4}
            output = self.request(response)
            self.assertEqual(output.reasoning_tokens, 4)
            self.assertEqual(output.output_len, 7)  # 3 visible + 4 reasoning, not 11.
            self.assertEqual(bench.calculate_usage_metrics([output], 10)["output_throughput"], .7)

    def test_chat_http_200_stream_error_is_failure(self):
        for error_event in (
            {"choices": [], "request_id": "repro-request", "outcome": "dependency_error",
             "error": {"code": "parse_error", "message": "unresolved header"}},
            {"type": "error", "message": "generation failed"},
        ):
            response = SyntheticResponse()

            async def events():
                response.now = 101
                yield b'data: {"choices":[{"delta":{"content":"partial answer"}}]}\n'
                response.now = 103
                yield ("data: " + json.dumps(error_event)).encode()
                yield b"data: [DONE]"

            response.content = events()
            with patch.object(bench, "_create_bench_client_session", return_value=response), patch.object(
                bench.time, "perf_counter", side_effect=lambda: response.now
            ):
                output = asyncio.run(bench.async_request_openai_chat_completions(self.input))
            self.assertFalse(output.success)
            self.assertIn("Chat stream error", output.error)
            self.assertEqual(output.generated_text, "partial answer")
            self.assertEqual(output.latency, 3)
            known = self.request(SyntheticResponse())
            metrics = bench.calculate_usage_metrics([known, output], 10)
            self.assertEqual(metrics["completed"], 1)
            self.assertEqual(metrics["failed"], 1)
            self.assertEqual(metrics["output_usage_coverage"], 1)
            self.assertEqual(metrics["output_throughput"], .7)

    def responses_request(self, response):
        self.input.api_url = "http://example/v1/responses"
        with patch.object(bench, "_create_bench_client_session", return_value=response), patch.object(
            bench.time, "perf_counter", side_effect=lambda: response.now
        ):
            return asyncio.run(bench.async_request_openai_responses(self.input))

    def test_responses_streaming_and_nonstreaming(self):
        for stream in (True, False):
            for reasoning in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
                self.args.disable_stream = not stream
                self.input.extra_request_body = {"ignore_eos": True, "reasoning_effort": "high"}
                response = SyntheticResponsesAPI(reasoning=reasoning)
                output = self.responses_request(response)
                self.assertTrue(output.success, output.error)
                self.assertEqual(response.payload["input"], self.input.prompt)
                self.assertEqual(response.payload["max_output_tokens"], 99)
                self.assertEqual(response.payload["reasoning"], {"effort": "high"})
                self.assertTrue(response.payload["ignore_eos"])
                self.assertFalse(response.payload["store"])
                for field in ("messages", "max_completion_tokens", "stream_options", "reasoning_effort"):
                    self.assertNotIn(field, response.payload)
                self.assertEqual(response.headers["Authorization"], "Bearer azure-token")
                self.assertEqual(response.headers["azureml-model-group"], "test-group")
                self.assertEqual((output.prompt_len, output.output_len, output.reasoning_tokens), (13, 7, 4))
                self.assertEqual(output.latency, 9)
                self.assertEqual(output.ttft, 1 if stream else 9)
                self.assertEqual(output.itl, [1, 1] if stream else [])
                self.assertEqual(output.average_inter_token_latency, 2 / 6 if stream else 0)
                metrics = bench.calculate_usage_metrics([output], 10)
                self.assertEqual(metrics["output_throughput"], .7)
                self.assertEqual(metrics["total_throughput"], 2)

    def test_responses_missing_usage_and_failures(self):
        missing = self.responses_request(SyntheticResponsesAPI(usage=False))
        self.assertTrue(missing.success)
        self.assertIsNone(missing.output_len)
        self.assertIsNone(missing.average_inter_token_latency)
        self.assertIsNone(bench.calculate_usage_metrics([missing], 10)["output_throughput"])
        for response in (
            SyntheticResponsesAPI(status="failed"),
            SyntheticResponsesAPI(status="incomplete", reason="content_filter"),
            SyntheticResponsesAPI(terminal=False),
        ):
            output = self.responses_request(response)
            self.assertFalse(output.success)
            self.assertTrue(output.error)
        limited = self.responses_request(SyntheticResponsesAPI(
            status="incomplete", reason="max_output_tokens"
        ))
        self.assertTrue(limited.success, limited.error)
        self.assertEqual(limited.completion_tokens, 7)

    def test_responses_payload_mapping(self):
        source = {
            "model": "muse-spark-1.3", "messages": self.input.prompt,
            "max_completion_tokens": 512, "max_output_tokens": 256,
            "stream_options": {"include_usage": True},
            "tools": [{"type": "function", "function": {
                "name": "weather", "parameters": {"type": "object"}
            }}],
            "tool_choice": {"type": "function", "function": {"name": "weather"}},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "schema": {"type": "object"}
            }},
        }
        payload = bench._responses_payload(source)
        self.assertEqual(payload["max_output_tokens"], 256)
        self.assertEqual(payload["tools"][0]["name"], "weather")
        self.assertFalse(payload["tools"][0]["strict"])
        self.assertEqual(payload["tool_choice"], {"type": "function", "name": "weather"})
        self.assertEqual(payload["text"]["format"]["name"], "answer")
        self.assertIn("messages", source)  # Conversion doesn't mutate dataset bodies.
        for extra in ({"n": 2}, {"background": True}, {"messages": [{"role": "tool", "content": "result"}]}):
            with self.assertRaises(ValueError):
                bench._responses_payload(source | extra)

    def test_encrypted_reasoning_without_observable_content(self):
        response = SyntheticResponsesAPI(status="incomplete", reason="max_output_tokens")
        response.final["reasoning"] = {"effort": "medium"}
        response.final["output"] = [
            {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": ""}]},
        ]
        response.final["usage"]["output_tokens"] = 600
        response.final["usage"]["output_tokens_details"]["reasoning_tokens"] = 0

        async def no_deltas():
            response.now = 106
            yield ("data: " + json.dumps({"type": "response.output_item.added",
                    "item": response.final["output"][0]})).encode()
            response.now = 109
            yield ("data: " + json.dumps({"type": "response.incomplete",
                    "response": response.final})).encode()

        response.content = no_deltas()
        output = self.responses_request(response)
        self.assertTrue(output.success, output.error)
        self.assertEqual(output.output_len, 600)
        self.assertIsNone(output.first_content_arrival)
        self.assertIsNone(output.average_inter_token_latency)
        self.assertEqual(output.itl, [])
        self.assertEqual(output.reasoning_effort, "medium")
        metrics = bench.calculate_usage_metrics([output], 10)
        self.assertEqual(metrics["ttft_coverage"], 0)
        self.assertEqual(metrics["successful_without_content"], 1)
        self.assertEqual(metrics["output_limit_requests"], 1)
        self.assertEqual(metrics["encrypted_reasoning_with_zero_reported_tokens"], 1)
        self.assertIsNone(metrics["average_ttft_ms"])
        self.assertEqual(metrics["output_throughput"], 60)

    def test_reasoning_subset_does_not_replace_missing_output_total(self):
        for responses_api in (False, True):
            output = bench.RequestFuncOutput(success=True)
            details = "output_tokens_details" if responses_api else "completion_tokens_details"
            bench._record_chat_usage(output, {"usage": {
                details: {"reasoning_tokens": 4}
            }}, responses_api)
            self.assertEqual(output.reasoning_tokens, 4)
            self.assertIsNone(output.completion_tokens)
            self.assertIsNone(bench.calculate_usage_metrics([output], 10)["output_throughput"])


if __name__ == "__main__":
    unittest.main()
