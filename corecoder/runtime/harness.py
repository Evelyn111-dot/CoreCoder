from .context import RuntimeContext
from .trace import RuntimeTrace


class RuntimeHarness:

    def __init__(
        self,
        agent,
        trace=None,
    ):
        self.agent = agent
        self.trace = trace or RuntimeTrace()

    def run(
        self,
        user_input: str,
        session_id: str,
        on_token=None,
        on_tool=None,
    ) -> str:

        context = RuntimeContext(
            session_id=session_id
        )

        context.start()
        self.trace.on_start(context)

        try:
            result = self.agent.chat(
                user_input,
                on_token=on_token,
                on_tool=on_tool,
                trace=self.trace,
                request_id=context.request_id,
            )

            context.complete()
            self.trace.on_complete(context)

            return result

        except Exception as e:
            context.fail(str(e))
            self.trace.on_error(context)
            raise
        finally:
            self.trace.print_summary(context.request_id)
            json_data = self.trace.export_json(context.request_id)

            print("\n========== Runtime JSON ==========")
            print(json_data)