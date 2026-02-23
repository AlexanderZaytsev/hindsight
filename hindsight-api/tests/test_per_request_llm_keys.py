"""
Tests for per-request LLM API key support.

Validates that:
1. RequestContext carries LLM/embeddings credential overrides from HTTP headers
2. LLMProvider.with_credentials() creates a new instance with overridden keys
3. OpenAIEmbeddings.with_api_key() creates a new instance with overridden key
4. MemoryEngine resolvers use caching and fall back to defaults
5. Backward compatibility: no headers = identical behavior
"""

import pytest

from hindsight_api.models import RequestContext
from hindsight_api.engine.llm_wrapper import LLMProvider
from hindsight_api.engine.embeddings import OpenAIEmbeddings


class TestRequestContextFields:
    """Test that RequestContext carries the new credential fields."""

    def test_default_values_are_none(self):
        ctx = RequestContext()
        assert ctx.llm_api_key is None
        assert ctx.llm_base_url is None
        assert ctx.embeddings_api_key is None

    def test_fields_can_be_set(self):
        ctx = RequestContext(
            llm_api_key="sk-llm-test",
            llm_base_url="https://custom-llm.example.com/v1",
            embeddings_api_key="sk-embed-test",
        )
        assert ctx.llm_api_key == "sk-llm-test"
        assert ctx.llm_base_url == "https://custom-llm.example.com/v1"
        assert ctx.embeddings_api_key == "sk-embed-test"

    def test_backward_compatibility(self):
        """Existing code that doesn't pass new fields still works."""
        ctx = RequestContext(api_key="old-key", internal=True)
        assert ctx.api_key == "old-key"
        assert ctx.internal is True
        assert ctx.llm_api_key is None
        assert ctx.llm_base_url is None
        assert ctx.embeddings_api_key is None


class TestLLMProviderWithCredentials:
    """Test LLMProvider.with_credentials() factory method."""

    def test_creates_new_instance_with_overridden_key(self):
        original = LLMProvider(
            provider="mock",
            api_key="original-key",
            base_url="https://api.example.com/v1",
            model="mock-model",
        )
        clone = original.with_credentials(api_key="new-key")

        assert clone is not original
        assert clone.api_key == "new-key"
        assert clone.base_url == original.base_url
        assert clone.model == original.model
        assert clone.provider == original.provider

    def test_overrides_base_url(self):
        original = LLMProvider(
            provider="mock",
            api_key="original-key",
            base_url="https://api.example.com/v1",
            model="mock-model",
        )
        clone = original.with_credentials(api_key="new-key", base_url="https://new-api.example.com/v1")

        assert clone.api_key == "new-key"
        assert clone.base_url == "https://new-api.example.com/v1"

    def test_preserves_service_tiers(self):
        original = LLMProvider(
            provider="mock",
            api_key="original-key",
            base_url="",
            model="mock-model",
            groq_service_tier="flex",
            openai_service_tier="flex",
        )
        clone = original.with_credentials(api_key="new-key")

        assert clone.groq_service_tier == "flex"
        assert clone.openai_service_tier == "flex"

    def test_preserves_reasoning_effort(self):
        original = LLMProvider(
            provider="mock",
            api_key="original-key",
            base_url="",
            model="mock-model",
            reasoning_effort="high",
        )
        clone = original.with_credentials(api_key="new-key")

        assert clone.reasoning_effort == "high"


class TestOpenAIEmbeddingsWithApiKey:
    """Test OpenAIEmbeddings.with_api_key() factory method."""

    def test_creates_new_instance_with_overridden_key(self):
        original = OpenAIEmbeddings(
            api_key="original-key",
            model="text-embedding-3-small",
            base_url="https://api.example.com/v1",
        )
        # Simulate initialization having detected dimension
        original._dimension = 1536

        clone = original.with_api_key("new-key")

        assert clone is not original
        assert clone.api_key == "new-key"
        assert clone.model == original.model
        assert clone.base_url == original.base_url
        assert clone.batch_size == original.batch_size
        assert clone.max_retries == original.max_retries

    def test_carries_over_dimension(self):
        original = OpenAIEmbeddings(api_key="original-key")
        original._dimension = 1536

        clone = original.with_api_key("new-key")
        assert clone._dimension == 1536

    def test_clone_has_no_client(self):
        """Clone should have a fresh client (not initialized yet)."""
        original = OpenAIEmbeddings(api_key="original-key")
        original._dimension = 1536

        clone = original.with_api_key("new-key")
        assert clone._client is None


class TestMemoryEngineResolvers:
    """Test MemoryEngine._resolve_llm_config and _resolve_embeddings caching."""

    def _make_engine_stub(self):
        """Create a minimal MemoryEngine-like object with resolver methods."""
        # Import the actual class to get the methods, but we'll test via a lightweight approach
        # to avoid needing a full DB setup.
        import functools
        import logging
        from hindsight_api.engine.embeddings import OpenAIEmbeddings, Embeddings
        from hindsight_api.engine.llm_wrapper import LLMProvider as LLMConfig

        logger = logging.getLogger(__name__)

        class Stub:
            pass

        stub = Stub()

        # Set up configs like MemoryEngine.__init__ does
        stub._llm_config = LLMConfig(provider="mock", api_key="default-key", base_url="", model="mock")
        stub._retain_llm_config = LLMConfig(provider="mock", api_key="retain-key", base_url="", model="mock")
        stub._reflect_llm_config = LLMConfig(provider="mock", api_key="reflect-key", base_url="", model="mock")
        stub._consolidation_llm_config = LLMConfig(provider="mock", api_key="consolidation-key", base_url="", model="mock")

        stub.embeddings = OpenAIEmbeddings(api_key="default-embed-key", model="text-embedding-3-small")
        stub.embeddings._dimension = 1536

        # Bind the resolver methods from MemoryEngine
        from hindsight_api.engine.memory_engine import MemoryEngine

        stub._resolve_llm_config = functools.lru_cache(maxsize=64)(
            lambda default_config_id, llm_api_key, llm_base_url=None: MemoryEngine._resolve_llm_config(stub, default_config_id, llm_api_key, llm_base_url)
        )
        stub._resolve_embeddings = functools.lru_cache(maxsize=64)(
            lambda embeddings_api_key: MemoryEngine._resolve_embeddings(stub, embeddings_api_key)
        )
        stub._get_effective_llm_config = lambda default_config, request_context: MemoryEngine._get_effective_llm_config(stub, default_config, request_context)
        stub._get_effective_embeddings = lambda request_context: MemoryEngine._get_effective_embeddings(stub, request_context)

        return stub

    def test_no_override_returns_default_llm(self):
        stub = self._make_engine_stub()
        ctx = RequestContext()
        result = stub._get_effective_llm_config(stub._retain_llm_config, ctx)
        assert result is stub._retain_llm_config

    def test_override_returns_new_llm(self):
        stub = self._make_engine_stub()
        ctx = RequestContext(llm_api_key="custom-key")
        result = stub._get_effective_llm_config(stub._retain_llm_config, ctx)
        assert result is not stub._retain_llm_config
        assert result.api_key == "custom-key"
        assert result.provider == stub._retain_llm_config.provider

    def test_llm_cache_same_key_returns_same_instance(self):
        stub = self._make_engine_stub()
        ctx1 = RequestContext(llm_api_key="custom-key")
        ctx2 = RequestContext(llm_api_key="custom-key")
        result1 = stub._get_effective_llm_config(stub._retain_llm_config, ctx1)
        result2 = stub._get_effective_llm_config(stub._retain_llm_config, ctx2)
        assert result1 is result2

    def test_llm_cache_different_key_returns_different_instance(self):
        stub = self._make_engine_stub()
        ctx1 = RequestContext(llm_api_key="key-1")
        ctx2 = RequestContext(llm_api_key="key-2")
        result1 = stub._get_effective_llm_config(stub._retain_llm_config, ctx1)
        result2 = stub._get_effective_llm_config(stub._retain_llm_config, ctx2)
        assert result1 is not result2
        assert result1.api_key == "key-1"
        assert result2.api_key == "key-2"

    def test_no_override_returns_default_embeddings(self):
        stub = self._make_engine_stub()
        ctx = RequestContext()
        result = stub._get_effective_embeddings(ctx)
        assert result is stub.embeddings

    def test_override_returns_new_embeddings(self):
        stub = self._make_engine_stub()
        ctx = RequestContext(embeddings_api_key="custom-embed-key")
        result = stub._get_effective_embeddings(ctx)
        assert result is not stub.embeddings
        assert result.api_key == "custom-embed-key"

    def test_embeddings_cache_same_key_returns_same_instance(self):
        stub = self._make_engine_stub()
        ctx1 = RequestContext(embeddings_api_key="custom-embed-key")
        ctx2 = RequestContext(embeddings_api_key="custom-embed-key")
        result1 = stub._get_effective_embeddings(ctx1)
        result2 = stub._get_effective_embeddings(ctx2)
        assert result1 is result2

    def test_different_default_configs_cached_separately(self):
        """Ensure retain and reflect LLM configs produce distinct cached instances."""
        stub = self._make_engine_stub()
        ctx = RequestContext(llm_api_key="shared-key")
        retain_result = stub._get_effective_llm_config(stub._retain_llm_config, ctx)
        reflect_result = stub._get_effective_llm_config(stub._reflect_llm_config, ctx)
        # Both have the same overridden key but come from different base configs
        assert retain_result.api_key == "shared-key"
        assert reflect_result.api_key == "shared-key"
        # They should be different instances (different default_config_id)
        assert retain_result is not reflect_result
