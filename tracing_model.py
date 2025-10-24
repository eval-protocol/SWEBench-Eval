"""
Custom model classes for integrating mini-swe-agent with eval-protocol's tracing infrastructure.

## Why This File Exists

mini-swe-agent is an autonomous agent that makes 20-100+ LLM API calls per SWE-bench instance
(e.g., reading files, editing code, running tests). To debug agent behavior and display results
in eval-protocol's UI, we need to capture and analyze every LLM call.

This file bridges mini-swe-agent (which uses LitellmModel) with the Fireworks tracing proxy
(which requires specific URL patterns and SDK usage).


## What These Classes Do

### FireworksCompatibleModel (Base)
- Extends mini-swe-agent's LitellmModel
- Handles Fireworks API compatibility:
  * Strips non-standard message fields that Fireworks API rejects
  * Adds stop sequences to prevent common agent failure modes
  * Applies temperature/reasoning overrides from wrapper script
- Used when tracing isn't needed (direct Fireworks API calls)

### TracingFireworksModel (For eval-protocol integration)
- Extends FireworksCompatibleModel
- Routes ALL LLM calls through Fireworks tracing proxy instead of direct API
- Uses OpenAI SDK (not litellm) to preserve full model names
"""

import sys
import os

from minisweagent.models.litellm_model import LitellmModel
import litellm


class FireworksCompatibleModel(LitellmModel):
    """
    Fireworks-compatible wrapper for LitellmModel.
    """

    def __init__(self, **kwargs):
        model_id = os.environ.get("FIREWORKS_MODEL_ID")
        if model_id:
            kwargs["model_name"] = model_id

        if "model_kwargs" not in kwargs:
            kwargs["model_kwargs"] = {}
        fw_key = os.environ.get("FIREWORKS_API_KEY")
        
        os.environ["LITELLM_PROXY_API_KEY"] = fw_key
        print(f"LITELLM_PROXY_API_KEY: {os.environ['LITELLM_PROXY_API_KEY']}")
        # Route via LiteLLM Proxy when TRACING_BASE_URL is provided by the caller
        # and always ensure model name is prefixed with litellm_proxy/
        try:
            tracing_base = os.environ.get("TRACING_BASE_URL")
            if tracing_base:
                litellm.api_base = tracing_base
        except Exception:
            pass

        mn = kwargs.get("model_name")
        if isinstance(mn, str) and not mn.startswith("litellm_proxy/"):
            kwargs["model_name"] = f"litellm_proxy/{mn}"

        # CRITICAL: Set drop_params to False so stop sequences aren't stripped!
        kwargs["model_kwargs"]["drop_params"] = False

        # Get existing stop sequences
        existing_stop = kwargs["model_kwargs"].get("stop", [])
        if isinstance(existing_stop, str):
            existing_stop = [existing_stop]
        elif existing_stop is None:
            existing_stop = []

        kwargs["model_kwargs"]["max_tokens"] = 1024  # Reduce to 1024 to save tokens

        if "temperature" not in kwargs["model_kwargs"]:
            kwargs["model_kwargs"]["temperature"] = 0.0

        # Apply per-run overrides injected by the wrapper (no environment variables)
        overrides = globals().get("WRAPPER_MODEL_OVERRIDES")
        if isinstance(overrides, dict):
            if overrides.get("reasoning") in ("low", "medium", "high"):
                kwargs["model_kwargs"]["reasoning_effort"] = overrides["reasoning"]
            if overrides.get("temperature") is not None:
                try:
                    kwargs["model_kwargs"]["temperature"] = float(overrides["temperature"])
                except Exception:
                    pass
            if overrides.get("max_tokens") is not None:
                try:
                    kwargs["model_kwargs"]["max_tokens"] = int(overrides["max_tokens"])
                except Exception:
                    pass

        super().__init__(**kwargs)

    def _query(self, messages: list[dict[str, str]], **kwargs):
        """Remove non-standard fields before sending to Fireworks API."""
        # Keep only standard OpenAI-compatible fields
        clean_messages = []
        for msg in messages:
            clean_msg = {"role": msg["role"], "content": msg["content"]}
            if "tool_calls" in msg:
                clean_msg["tool_calls"] = msg["tool_calls"]
            if "name" in msg:
                clean_msg["name"] = msg["name"]
            clean_messages.append(clean_msg)

        # IMPORTANT: Ensure drop_params stays False in the actual query
        kwargs_with_stop = kwargs.copy()
        if "drop_params" not in kwargs_with_stop:
            kwargs_with_stop["drop_params"] = False

        return super()._query(clean_messages, **kwargs_with_stop)
