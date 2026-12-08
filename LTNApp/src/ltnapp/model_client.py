"""LLM client protocol with Gemini and Ollama local backend implementations."""

from __future__ import annotations

import time
from types import TracebackType
from typing import Any, Literal, Protocol, Self

import httpx
import ollama
from google import genai
from google.genai import types

from .helpers import DLOG
from .model_resource import ModelPrompt, ModelResult
from .settings import ModelDefaults, PrjEnv, PrjModels

__all__ = ["GeminiModel", "LocalModel", "ModelClient", "load_model"]


class ModelClient(Protocol):
    """Protocol for LLM backends used by Transcript formatting methods."""

    def query(
        self,
        prompt: str,
        *,
        sysprompt: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_output_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> ModelResult:
        """Query the model with a user prompt and optional generation settings.

        Args:
            prompt: The prompt text to send to the model.
            sysprompt: Optional system instruction guiding model behavior.
            temperature: Optional sampling temperature.
            top_p: Optional nucleus sampling threshold.
            top_k: Optional top-k sampling limit.
            max_output_tokens: Optional cap on generated tokens.
            stop_sequences: Optional list of stop strings.
            seed: Optional random seed for reproducibility.
            **kwargs: Additional backend-specific options (e.g., ``num_ctx``,
                ``repeat_penalty``, ``keep_alive``, ``options`` for Ollama, or
                ``thinking_config`` / ``response_mime_type`` for Gemini).

        Returns:
            ModelResult containing the generated text and raw response.
        """
        ...


class GeminiModel:
    """Thin wrapper around the google-genai client matching the ModelClient protocol."""

    def __init__(
        self,
        client: genai.Client,
        model_name: str,
        **default_config: Any,
    ) -> None:
        """Initialize the Gemini model wrapper.

        Args:
            client: Authenticated google-genai client instance.
            model_name: Name of the Gemini model to invoke.
            **default_config: Default GenerateContentConfig keyword arguments applied
                to every query unless overridden per call.
        """
        self._client = client
        self.model_name = model_name
        self._default_config: dict[str, Any] = {
            k: v for k, v in default_config.items() if v is not None
        }

    def query(
        self,
        prompt: str,
        *,
        sysprompt: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_output_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> ModelResult:
        """Send a prompt to the configured Gemini model.

        Args:
            prompt: The prompt text to send to the model.
            sysprompt: Optional system instruction for the request.
            temperature: Optional sampling temperature.
            top_p: Optional nucleus sampling threshold.
            top_k: Optional top-k sampling limit.
            max_output_tokens: Optional cap on generated tokens.
            stop_sequences: Optional list of stop strings.
            seed: Optional random seed for reproducibility.
            **kwargs: Extra GenerateContentConfig fields (e.g. ``thinking_config``,
                ``response_mime_type``, ``safety_settings``).

        Returns:
            ModelResult containing the stripped response text and raw SDK response.
        """
        model_prompt = ModelPrompt(prompt, sysprompt=sysprompt)
        config_kwargs = model_prompt.gemini_config(
            self._default_config,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_output_tokens=max_output_tokens,
            stop_sequences=stop_sequences,
            seed=seed,
            **kwargs,
        )
        request = model_prompt.gemini_request(self.model_name, config_kwargs)
        config = types.GenerateContentConfig(**request["config"]) if request["config"] else None

        response = self._client.models.generate_content(
            model=request["model"],
            contents=request["contents"],
            config=config,
        )
        text = (response.text or "").strip()
        if not text:
            DLOG.warning(f"Model '{self.model_name}' returned empty text.")
        return {"text": text, "raw": response}


class LocalModel:
    """Local LLM client powered by the official ``ollama`` Python SDK.

    Ollama automatically detects and offloads layers to available GPUs (CUDA/ROCm/Metal)
    while still exposing full runtime granularity via ``options`` (``num_ctx``,
    ``temperature``, ``top_p``, ``top_k``, ``repeat_penalty``, ``num_predict``,
    ``stop``, ``seed``, etc.).

    Attributes:
        model_name: Ollama model tag/name sent on each request.
        host: Normalized Ollama server base URL (e.g. ``"http://localhost:11434"``).

    Methods:
        query(...): Send a chat completion request and return a ``ModelResult``.
        unload(): Immediately evict the model from Ollama GPU/RAM (``keep_alive=0``).
        close(): Alias for ``unload()``, also invoked automatically on ``with`` exit.
    """

    def __init__(
        self,
        model: str = ModelDefaults.MODEL,
        *,
        host: str = ModelDefaults.LOCALHOST_URL,
        num_ctx: int = ModelDefaults.NUM_CTX,
        temperature: float = ModelDefaults.TEMPERATURE,
        top_p: float = ModelDefaults.TOP_P,
        top_k: int = ModelDefaults.TOP_K,
        repeat_penalty: float = ModelDefaults.REPEAT_PENALTY,
        max_output_tokens: int | None = ModelDefaults.MAX_OUTPUT_TOKENS,
        stop_sequences: list[str] | None = ModelDefaults.STOP_SEQUENCES,
        seed: int | None = ModelDefaults.SEED,
        enable_thinking: bool | Literal["low", "medium", "high", "inline"] = ModelDefaults.ENABLE_THINKING,
        keep_alive: float | str | None = None,
        timeout: float = ModelDefaults.TIMEOUT,
        verbose: bool = False,
        **default_options: Any,
    ) -> None:
        """Initialize an Ollama-backed local model client.

        Args:
            model: Ollama model tag/name (defaults to ``ModelDefaults.MODEL``).
            host: Ollama server URL (defaults to ``ModelDefaults.LOCALHOST_URL``).
            num_ctx: Default context window size in tokens.
            temperature: Default sampling temperature.
            top_p: Default nucleus sampling probability threshold.
            top_k: Default top-k sampling token limit.
            repeat_penalty: Default repetition penalty.
            max_output_tokens: Default maximum generated tokens (Ollama ``num_predict``).
            stop_sequences: Default list of stop strings.
            seed: Default random seed for reproducibility.
            enable_thinking: Default reasoning/thinking mode passed to Ollama ``think``.
            keep_alive: How long Ollama keeps the model loaded after a request
                (e.g. ``"5m"``, ``0`` to unload immediately, ``None`` for server default).
            timeout: HTTP timeout in seconds forwarded to ``ollama.Client``.
            verbose: If True, logs resolved options and token/timing stats on each query.
            **default_options: Additional default Ollama ``options`` keys (e.g. ``min_p``,
                ``presence_penalty``, ``frequency_penalty``, ``num_gpu``, ``num_thread``).
        """
        self.model_name = model
        self.host = host.strip().rstrip("/")
        self._timeout = timeout
        self._verbose = verbose
        self._keep_alive = keep_alive
        self._enable_thinking = enable_thinking

        self._default_options: dict[str, Any] = {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            **{k: v for k, v in default_options.items() if v is not None},
        }
        if max_output_tokens is not None:
            self._default_options["num_predict"] = max_output_tokens
        if stop_sequences is not None:
            self._default_options["stop"] = stop_sequences
        if seed is not None:
            self._default_options["seed"] = seed

        self._client = self._init_client()
        DLOG.info(
            f"Configured Ollama LocalModel '{self.model_name}' at '{self.host}' "
            f"(num_ctx={num_ctx})."
        )

    def _init_client(self) -> ollama.Client:
        client = ollama.Client(host=self.host, timeout=self._timeout)
        try:
            client.show(self.model_name)
        except ollama.ResponseError as exc:
            if exc.status_code != 404:
                raise
            DLOG.info(
                f"Ollama model '{self.model_name}' not found locally (HTTP 404). Pulling..."
            )
            pull_client = ollama.Client(host=self.host, timeout=None)
            last_status: str | None = None
            last_pct_bucket = -1
            for progress in pull_client.pull(self.model_name, stream=True):
                if not self._verbose:
                    continue

                is_dict = isinstance(progress, dict)
                status = progress.get("status") if is_dict else getattr(progress, "status", None)
                total = progress.get("total") if is_dict else getattr(progress, "total", None)
                completed = (
                    progress.get("completed") if is_dict else getattr(progress, "completed", None)
                )

                if status != last_status:
                    last_status = status
                    last_pct_bucket = -1
                    if status and not total:
                        DLOG.info(f"Pulling '{self.model_name}': {status}")

                if total and completed is not None:
                    pct = int((completed / total) * 100)
                    pct_bucket = pct // 2
                    if pct_bucket > last_pct_bucket:
                        last_pct_bucket = pct_bucket
                        completed_mb = completed / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        DLOG.info(
                            f"Pulling '{self.model_name}' ({status}): "
                            f"{pct}% ({completed_mb:.1f}/{total_mb:.1f} MB)"
                        )
            client = ollama.Client(host=self.host, timeout=self._timeout)
        return client

    def unload(self) -> None:
        """Ask Ollama to unload the model from GPU/RAM immediately (``keep_alive=0``)."""
        try:
            self._client.chat(model=self.model_name, messages=[], keep_alive=0)
            DLOG.info(f"Unloaded Ollama model '{self.model_name}' from memory.")
        except (ollama.ResponseError, httpx.HTTPError, OSError) as exc:
            DLOG.warning(f"Failed to unload Ollama model '{self.model_name}': {exc}")

    def close(self) -> None:
        """Unload the model from Ollama memory."""
        self.unload()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.unload()

    @staticmethod
    def _extract_message(response: Any) -> tuple[str, str]:
        """Return ``(content, thinking)`` from an Ollama response or stream chunk."""
        message = getattr(response, "message", None)
        if message is not None:
            return (
                getattr(message, "content", None) or "",
                getattr(message, "thinking", None) or "",
            )
        if isinstance(response, dict):
            msg_dict = response.get("message") or {}
            return msg_dict.get("content") or "", msg_dict.get("thinking") or ""
        return "", ""

    def _stream_chat(
        self,
        request: dict[str, Any],
        stream_interval: float,
    ) -> tuple[str, str, Any]:
        """Stream an Ollama chat request, echoing partial output to stdout.

        Args:
            request: Ollama ``chat`` payload with ``stream`` set to ``True``.
            stream_interval: Minimum seconds between console updates.

        Returns:
            Tuple of ``(content, thinking, final_chunk)``.
        """
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        pending: list[str] = []
        final_chunk: Any = None
        last_emit = time.monotonic()

        print(f"\n--- {self.model_name} response ---", flush=True)
        for chunk in self._client.chat(**request):
            final_chunk = chunk
            delta, think_delta = self._extract_message(chunk)

            if think_delta:
                thinking_parts.append(think_delta)
            if delta:
                content_parts.append(delta)
                pending.append(delta)

            now = time.monotonic()
            if pending and now - last_emit >= stream_interval:
                print("".join(pending), end="", flush=True)
                pending.clear()
                last_emit = now

        if pending:
            print("".join(pending), end="", flush=True)
        print("\n--- end response ---", flush=True)

        return "".join(content_parts), "".join(thinking_parts), final_chunk

    def _run_chat(
        self,
        request: dict[str, Any],
        *,
        stream: bool,
        stream_interval: float,
    ) -> tuple[str, str, Any]:
        """Execute an Ollama chat request, returning ``(content, thinking, raw)``."""
        try:
            if stream:
                return self._stream_chat(request, stream_interval)
                
            response = self._client.chat(**request)
            content, thinking = self._extract_message(response)
            return content, thinking, response
        except ollama.ResponseError as exc:
            DLOG.error(
                f"Ollama error for model '{self.model_name}' at '{self.host}' "
                f"(status {exc.status_code}): {exc.error}. "
                f"Ensure the model is pulled (`ollama pull {self.model_name}`)."
            )
            raise
        except Exception as exc:
            DLOG.error(
                f"Failed to query Ollama at '{self.host}': {exc}. "
                "Ensure the Ollama server is running (`ollama serve`)."
            )
            raise

    def query(
        self,
        prompt: str,
        *,
        sysprompt: str | None = None,
        system_role: Literal["system", "developer"] = ModelDefaults.SYSTEM_ROLE,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = ModelDefaults.TOOLS,
        enable_thinking: bool | Literal["low", "medium", "high", "inline"] | None = None,
        num_ctx: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        max_output_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
        seed: int | None = None,
        keep_alive: float | str | None = None,
        format: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
        stream: bool = True,
        stream_interval: float = 1.0,
        **kwargs: Any,
    ) -> ModelResult:
        """Query the configured Ollama model via ``ollama.Client.chat``.

        Every parameter defaults to the instance configuration (which in turn defaults
        to ``ModelDefaults``) and can be overridden per call.

        Args:
            prompt: User prompt text to send to the model.
            sysprompt: Optional system/developer instruction guiding model behavior.
            system_role: Role used for ``sysprompt`` (``"system"`` or ``"developer"``).
            messages: Optional prior conversation messages inserted before ``prompt``.
            tools: Optional list of tool/function declarations supported by Ollama.
            enable_thinking: Reasoning mode (``False``, ``True``, ``"low"``/``"medium"``/
                ``"high"``, or ``"inline"``). ``"inline"`` injects ``<|think|>`` into the
                system prompt instead of passing ``think`` to Ollama. Defaults to the
                instance setting.
            num_ctx: Optional per-call context window size in tokens.
            temperature: Optional per-call sampling temperature.
            top_p: Optional per-call nucleus sampling threshold.
            top_k: Optional per-call top-k sampling token limit.
            repeat_penalty: Optional per-call repetition penalty.
            max_output_tokens: Optional cap on generated tokens (Ollama ``num_predict``).
            stop_sequences: Optional list of stop strings.
            seed: Optional random seed for reproducibility.
            keep_alive: Optional override for how long Ollama retains the model in VRAM.
            format: Optional Ollama structured output format (``"json"`` or JSON Schema dict).
            options: Optional dict of additional Ollama runtime options merged last
                (e.g. ``min_p``, ``presence_penalty``, ``frequency_penalty``, ``num_gpu``).
            stream: If True (default), stream tokens from Ollama and echo partial
                output to stdout every ``stream_interval`` seconds.
            stream_interval: Minimum seconds between console updates while streaming.
            **kwargs: Extra keyword arguments forwarded to ``ollama.Client.chat``.

        Returns:
            ModelResult containing the stripped response text and raw Ollama ChatResponse.

        Raises:
            ollama.ResponseError: If Ollama returns an API error (e.g. model not pulled).
        """
        eff_think = self._enable_thinking if enable_thinking is None else enable_thinking
        inline_think = eff_think == "inline"
        ollama_think = False if inline_think else eff_think

        model_prompt = ModelPrompt(
            prompt,
            sysprompt=sysprompt,
            system_role=system_role,
            messages=messages,
            enable_inline_think=inline_think,
        )

        resolved_options = model_prompt.ollama_options(
            self._default_options,
            num_ctx=num_ctx,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            num_predict=max_output_tokens,
            stop=stop_sequences,
            seed=seed,
        )
        if options:
            resolved_options.update({k: v for k, v in options.items() if v is not None})

        eff_keep_alive = self._keep_alive if keep_alive is None else keep_alive

        request = model_prompt.ollama_request(
            self.model_name,
            resolved_options,
            stream=stream,
            think=ollama_think,
            tools=tools,
            keep_alive=eff_keep_alive,
            format=format,
            **kwargs,
        )

        if self._verbose:
            DLOG.info(
                f"Querying Ollama model='{self.model_name}' think={eff_think} "
                f"options={resolved_options}"
            )
            DLOG.debug(f"Ollama request messages ({len(request['messages'])}): {request['messages']}")
        else:
            DLOG.debug(
                f"Querying Ollama model='{self.model_name}' think={eff_think} "
                f"options={resolved_options}"
            )

        content, thinking, response = self._run_chat(
            request,
            stream=stream,
            stream_interval=stream_interval,
        )

        text = content.strip()
        if not text:
            DLOG.warning(f"Model '{self.model_name}' returned empty text.")

        if self._verbose:
            prompt_tokens = getattr(response, "prompt_eval_count", None)
            eval_tokens = getattr(response, "eval_count", None)
            eval_ns = getattr(response, "eval_duration", None)
            tok_s = (
                f"{eval_tokens / (eval_ns / 1e9):.1f} tok/s"
                if eval_tokens and eval_ns
                else "n/a"
            )
            DLOG.info(
                f"Ollama response: prompt_tokens={prompt_tokens}, "
                f"output_tokens={eval_tokens}, speed={tok_s}"
            )
            DLOG.debug(f"Ollama raw response: {response}")
            if thinking:
                DLOG.debug(f"Ollama response thinking: {thinking}")
            DLOG.debug(f"Ollama response text ({len(text)} chars): {text}")

        return {"text": text, "raw": response}


def load_model(
    model_name: str = PrjModels.FORMAT_TRANSCRIPT_API,
    **default_config: Any,
) -> ModelClient:
    """Instantiate and return the default Gemini model client.

    Args:
        model_name: Model identifier to use for generation.
        **default_config: Optional default generation parameters forwarded to GeminiModel.

    Returns:
        Configured ModelClient instance.

    Raises:
        ValueError: If GEMINI_API_KEY is not set in the environment.
    """
    DLOG.info(f"Loading model '{model_name}'...")
    if not PrjEnv.GEMINI_API_KEY:
        DLOG.error("Missing GEMINI_API_KEY in environment variables.")
        raise ValueError("Missing GEMINI_API_KEY in environment.")
    client = genai.Client(api_key=PrjEnv.GEMINI_API_KEY)
    return GeminiModel(client=client, model_name=model_name, **default_config)
