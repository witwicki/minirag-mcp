from collections.abc import Sequence
from typing import Type
import inspect
import json
import fastmcp
from fastmcp.server.context import _parse_model_preferences
from mcp.types import (
    AudioContent,
    ClientCapabilities,
    CreateMessageResult,
    ImageContent,
    IncludeContext,
    ModelPreferences,
    SamplingCapability,
    SamplingMessage,
    TextContent,
)
from mcp.types import CreateMessageRequestParams as SamplingParams
import pydantic
from pydantic import BaseModel, Field





class AnswerWithCitations(BaseModel):
    answer: str = Field(description="The answer to the user's query")
    sources: list[str] = Field(description="Specific source(s) of this answer worth citing, as distilled from the documents")



def generate_strict_json_schema(model: Type[pydantic.BaseModel]) -> dict:
    """Helper function to enforce strictness following OpenAI's Structured Outputs guidelines"""
    model.model_config = pydantic.ConfigDict(strict=True, extra="forbid")
    #schema_dictionary = model.model_json_schema()
    #return {"type": "json_schema", "strict": True, "json_schema": schema_dictionary}
    schema = model.model_json_schema()
    del schema["title"]
    schema["strict"] = True
    return {
        "type": "json_schema",
        "json_schema": {
            "name": model.__name__,
            "schema": schema,
            "strict": True
        }
    }



def augment_system_prompt(system_msg: str, structured_output: dict) -> str:
    return f"""{system_msg}

    Your response MUST be a single, valid JSON object, with no additional text, commentary, or explanations.

    Follow this exact json schema:
    {json.dumps(structured_output, indent=2)}
    """


async def sample_structured_output(
    ctx: fastmcp.Context,
    output_schema: dict | None, # as a schema
    messages: str | Sequence[str | SamplingMessage],
    system_prompt: str | None = None,
    include_context: IncludeContext | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    model_preferences: ModelPreferences | str | list[str] | None = None,
    client_supports_structured_sampling = True,
) -> TextContent | ImageContent | AudioContent:
    """
    Expanded implementation of fastmcp's ctx.sample() method that additionally prescribes structured output
    using the `metadata` field of `sampling_params`.

    Call this method to send a sampling request to the client to request an LLM completion and await the response.
    The client must be appropriately configured, or the request will error.

    Note: A custom MCP client should use `sampling_params.metadata.structured_output` directly.  For compatibility with existing MCP clients,
    set client_supports_structured_sampling=False, and we will include the metadata at the end of the system message.
    """
    metadata = {}
    system_prompt_prime = system_prompt
    if output_schema:
        system_prompt_prime = system_prompt if client_supports_structured_sampling else augment_system_prompt(system_prompt or "", output_schema)
        metadata = {"structured_output": output_schema}

    if max_tokens is None:
        max_tokens = 512

    if isinstance(messages, str):
        sampling_messages = [
                SamplingMessage(
                content=TextContent(text=messages, type="text"), role="user"
            )
        ]
    elif isinstance(messages, Sequence):
        sampling_messages = [
            SamplingMessage(content=TextContent(text=m, type="text"), role="user")
            if isinstance(m, str)
            else m
            for m in messages
        ]

    should_fallback = (
        ctx.fastmcp.sampling_handler_behavior == "fallback"
        and not ctx.session.check_client_capability(
            capability=ClientCapabilities(sampling=SamplingCapability())
        )
    )

    if ctx.fastmcp.sampling_handler_behavior == "always" or should_fallback:
        if ctx.fastmcp.sampling_handler is None:
            raise ValueError("Client does not support sampling")
        if ctx.request_context is None:
            raise ValueError("Request context has not been initialized properly")

        create_message_result = ctx.fastmcp.sampling_handler(
            sampling_messages,
            SamplingParams(
                systemPrompt=system_prompt_prime,
                messages=sampling_messages,
                metadata=metadata,
                temperature=temperature,
                maxTokens=max_tokens,
                modelPreferences=_parse_model_preferences(model_preferences),
            ),
            ctx.request_context,
        )

        if inspect.isawaitable(create_message_result):
            create_message_result = await create_message_result

        if isinstance(create_message_result, str):
            return TextContent(text=create_message_result, type="text")

        if isinstance(create_message_result, CreateMessageResult):
            return create_message_result.content

        else:
            raise ValueError(
                f"Unexpected sampling handler result: {create_message_result}"
            )

    result: CreateMessageResult = await ctx.session.create_message(
        messages=sampling_messages,
        system_prompt=system_prompt_prime,
        metadata=metadata,
        include_context=include_context,
        temperature=temperature,
        max_tokens=max_tokens,
        model_preferences=_parse_model_preferences(model_preferences),
        related_request_id=ctx.request_id,
    )

    return result.content
