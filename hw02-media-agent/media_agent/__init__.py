import os

from openinference.instrumentation.pydantic_ai import OpenInferenceSpanProcessor
from openinference.semconv.resource import ResourceAttributes
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

import media_agent.core.settings  # noqa: F401  loads .env before the PHOENIX_* settings are read


def _setup_tracing() -> TracerProvider | None:
    """
    Send agent spans to Phoenix when PHOENIX_COLLECTOR_ENDPOINT is set.

    Returns:
        TracerProvider | None: The global tracer provider, or None when tracing is off.
    """
    collector = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").strip().rstrip("/")
    if not collector:
        return None

    project = os.getenv("PHOENIX_PROJECT_NAME") or "default"
    headers = {"X-Project-Name": project}
    api_key = os.getenv("PHOENIX_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    provider = TracerProvider(resource=Resource.create({ResourceAttributes.PROJECT_NAME: project}))
    provider.add_span_processor(OpenInferenceSpanProcessor())
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=f"{collector}/v1/traces",
                headers=headers,
            ),
        )
    )
    trace.set_tracer_provider(provider)
    return provider


tracer_provider = _setup_tracing()
