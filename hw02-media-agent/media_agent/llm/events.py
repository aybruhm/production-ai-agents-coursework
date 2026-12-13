from pydantic_ai.messages import FunctionToolCallEvent


class ToolCallPrinter:
    def __init__(self, agent):
        """
        Create a printer for one agent's tool calls.

        Args:
            agent: The agent whose tool calls to print.
        """
        self.agent_name = agent.name

    async def _print(self, ctx, event):
        """
        Print a TOOL CALL line for each tool call event, including those in nested streams.

        Args:
            ctx: The run context.
            event: An event, or a stream of events.
        """
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self._print(ctx, sub)
            return
        if isinstance(event, FunctionToolCallEvent):
            print(f"TOOL CALL ({self.agent_name}): {event.part.tool_name}({event.part.args})")

    async def __call__(self, ctx, event):
        """
        Handle an event stream from an agent run.

        Args:
            ctx: The run context.
            event: The event stream.
        """
        await self._print(ctx, event)
