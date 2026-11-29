"""Core Swarm orchestration engine."""
import copy
import json
import time
import logging
from collections import defaultdict
from typing import List, Callable, Optional, Union

from openai import OpenAI, APIConnectionError, RateLimitError, APITimeoutError, APIStatusError

from .util import function_to_json, debug_print, merge_chunk
from .types import (
    Agent,
    AgentFunction,
    ChatCompletionMessage,
    ChatCompletionMessageToolCall,
    Function,
    Response,
    Result,
)

__CTX_VARS_NAME__ = "context_variables"

logger = logging.getLogger(__name__)

# Default retry configuration
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 1.0  # seconds
RETRYABLE_EXCEPTIONS = (APIConnectionError, RateLimitError, APITimeoutError)


class Swarm:
    """
    Stateless multi-agent orchestration engine.

    Manages agent handoffs, tool calls, and context variable passing
    without maintaining any server-side state between runs.
    """

    def __init__(self, client=None, max_retries: int = DEFAULT_MAX_RETRIES,
                 retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY):
        if not client:
            client = OpenAI()
        self.client = client
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay

    def _call_with_retry(self, **create_params):
        """
        Call the OpenAI API with exponential backoff retry for transient errors.

        Retries on: connection errors, rate limits, timeouts.
        Does NOT retry on: authentication errors, invalid requests, etc.
        """
        last_exception = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.chat.completions.create(**create_params)
            except RETRYABLE_EXCEPTIONS as e:
                last_exception = e
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** attempt)
                    logger.warning(
                        "API call failed (attempt %d/%d): %s. Retrying in %.1fs...",
                        attempt + 1, self.max_retries + 1, str(e), delay,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "API call failed after %d attempts: %s",
                        self.max_retries + 1, str(e),
                    )
        raise last_exception

    def get_chat_completion(
        self,
        agent: Agent,
        history: List,
        context_variables: dict,
        model_override: str,
        stream: bool,
        debug: bool,
    ) -> ChatCompletionMessage:
        """Get a chat completion from the API for the given agent and history."""
        context_variables = defaultdict(str, context_variables)
        instructions = (
            agent.instructions(context_variables)
            if callable(agent.instructions)
            else agent.instructions
        )
        messages = [{"role": "system", "content": instructions}] + history
        debug_print(debug, "Getting chat completion for...:", messages)

        tools = [function_to_json(f) for f in agent.functions]
        # hide context_variables from model
        for tool in tools:
            params = tool["function"]["parameters"]
            params["properties"].pop(__CTX_VARS_NAME__, None)
            if __CTX_VARS_NAME__ in params["required"]:
                params["required"].remove(__CTX_VARS_NAME__)

        create_params = {
            "model": model_override or agent.model,
            "messages": messages,
            "tools": tools or None,
            "tool_choice": agent.tool_choice,
            "stream": stream,
        }

        if tools:
            create_params["parallel_tool_calls"] = agent.parallel_tool_calls

        return self._call_with_retry(**create_params)

    def handle_function_result(self, result, debug) -> Result:
        """Convert a function's return value into a standardized Result."""
        match result:
            case Result() as result:
                return result

            case Agent() as agent:
                return Result(
                    value=json.dumps({"assistant": agent.name}),
                    agent=agent,
                )
            case _:
                try:
                    return Result(value=str(result))
                except Exception as e:
                    error_message = f"Failed to cast response to string: {result}. Make sure agent functions return a string or Result object. Error: {str(e)}"
                    debug_print(debug, error_message)
                    raise TypeError(error_message)

    @staticmethod
    def _tool_message(tool_call: ChatCompletionMessageToolCall, name: str, content: str) -> dict:
        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "tool_name": name,
            "content": content,
        }

    def handle_tool_calls(
        self,
        tool_calls: List[ChatCompletionMessageToolCall],
        functions: List[AgentFunction],
        context_variables: dict,
        debug: bool,
    ) -> Response:
        """Execute tool calls and collect results."""
        function_map = {f.__name__: f for f in functions}
        partial_response = Response(
            messages=[], agent=None, context_variables={})

        for tool_call in tool_calls:
            name = tool_call.function.name
            # handle missing tool case, skip to next tool
            if name not in function_map:
                debug_print(debug, f"Tool {name} not found in function map.")
                partial_response.messages.append(
                    self._tool_message(tool_call, name, f"Error: Tool {name} not found.")
                )
                continue

            raw_arguments = tool_call.function.arguments
            if raw_arguments in (None, ""):
                args = {}
            else:
                try:
                    args = json.loads(raw_arguments)
                except (json.JSONDecodeError, TypeError) as e:
                    error_msg = f"Error parsing arguments for tool {name}: {type(e).__name__}: {str(e)}"
                    debug_print(debug, error_msg)
                    partial_response.messages.append(self._tool_message(tool_call, name, error_msg))
                    continue

            if not isinstance(args, dict):
                error_msg = (
                    f"Error parsing arguments for tool {name}: "
                    f"expected JSON object, got {type(args).__name__}"
                )
                debug_print(debug, error_msg)
                partial_response.messages.append(self._tool_message(tool_call, name, error_msg))
                continue

            debug_print(
                debug, f"Processing tool call: {name} with arguments {args}")

            func = function_map[name]
            # pass context_variables to agent functions
            if __CTX_VARS_NAME__ in func.__code__.co_varnames:
                args[__CTX_VARS_NAME__] = context_variables

            try:
                raw_result = function_map[name](**args)
            except Exception as e:
                error_msg = f"Error executing tool {name}: {type(e).__name__}: {str(e)}"
                debug_print(debug, error_msg)
                partial_response.messages.append(self._tool_message(tool_call, name, error_msg))
                continue

            result: Result = self.handle_function_result(raw_result, debug)
            partial_response.messages.append(self._tool_message(tool_call, name, result.value))
            partial_response.context_variables.update(result.context_variables)
            if result.agent:
                partial_response.agent = result.agent

        return partial_response

    def run_and_stream(
        self,
        agent: Agent,
        messages: List,
        context_variables: Optional[dict] = None,
        model_override: Optional[str] = None,
        debug: bool = False,
        max_turns: Union[int, float] = float("inf"),
        execute_tools: bool = True,
    ):
        """Run the agent loop in streaming mode, yielding chunks."""
        active_agent = agent
        context_variables = copy.deepcopy(context_variables or {})
        history = copy.deepcopy(messages)
        init_len = len(messages)

        while len(history) - init_len < max_turns:

            message = {
                "content": "",
                "sender": active_agent.name,
                "role": "assistant",
                "function_call": None,
                "tool_calls": defaultdict(
                    lambda: {
                        "function": {"arguments": "", "name": ""},
                        "id": "",
                        "type": "",
                    }
                ),
            }

            # get completion with current history, agent
            completion = self.get_chat_completion(
                agent=active_agent,
                history=history,
                context_variables=context_variables,
                model_override=model_override,
                stream=True,
                debug=debug,
            )

            yield {"delim": "start"}
            for chunk in completion:
                delta = json.loads(chunk.choices[0].delta.model_dump_json())
                if delta["role"] == "assistant":
                    delta["sender"] = active_agent.name
                yield delta
                delta.pop("role", None)
                delta.pop("sender", None)
                merge_chunk(message, delta)
            yield {"delim": "end"}

            message["tool_calls"] = list(
                message.get("tool_calls", {}).values())
            if not message["tool_calls"]:
                message["tool_calls"] = None
            debug_print(debug, "Received completion:", message)
            history.append(message)

            if not message["tool_calls"] or not execute_tools:
                debug_print(debug, "Ending turn.")
                break

            # convert tool_calls to objects
            tool_calls = []
            for tool_call in message["tool_calls"]:
                function = Function(
                    arguments=tool_call["function"]["arguments"],
                    name=tool_call["function"]["name"],
                )
                tool_call_object = ChatCompletionMessageToolCall(
                    id=tool_call["id"], function=function, type=tool_call["type"]
                )
                tool_calls.append(tool_call_object)

            # handle function calls, updating context_variables, and switching agents
            partial_response = self.handle_tool_calls(
                tool_calls, active_agent.functions, context_variables, debug
            )
            history.extend(partial_response.messages)
            context_variables.update(partial_response.context_variables)
            if partial_response.agent:
                active_agent = partial_response.agent

        yield {
            "response": Response(
                messages=history[init_len:],
                agent=active_agent,
                context_variables=context_variables,
            )
        }

    def run(
        self,
        agent: Agent,
        messages: List,
        context_variables: Optional[dict] = None,
        model_override: Optional[str] = None,
        stream: bool = False,
        debug: bool = False,
        max_turns: Union[int, float] = float("inf"),
        execute_tools: bool = True,
    ) -> Response:
        """Run the agent loop and return the final response."""
        if stream:
            return self.run_and_stream(
                agent=agent,
                messages=messages,
                context_variables=context_variables,
                model_override=model_override,
                debug=debug,
                max_turns=max_turns,
                execute_tools=execute_tools,
            )
        active_agent = agent
        context_variables = copy.deepcopy(context_variables or {})
        history = copy.deepcopy(messages)
        init_len = len(messages)

        while len(history) - init_len < max_turns and active_agent:

            # get completion with current history, agent
            completion = self.get_chat_completion(
                agent=active_agent,
                history=history,
                context_variables=context_variables,
                model_override=model_override,
                stream=stream,
                debug=debug,
            )
            message = completion.choices[0].message
            debug_print(debug, "Received completion:", message)
            message.sender = active_agent.name
            history.append(
                json.loads(message.model_dump_json())
            )  # to avoid OpenAI types (?)

            if not message.tool_calls or not execute_tools:
                debug_print(debug, "Ending turn.")
                break

            # handle function calls, updating context_variables, and switching agents
            partial_response = self.handle_tool_calls(
                message.tool_calls, active_agent.functions, context_variables, debug
            )
            history.extend(partial_response.messages)
            context_variables.update(partial_response.context_variables)
            if partial_response.agent:
                active_agent = partial_response.agent

        return Response(
            messages=history[init_len:],
            agent=active_agent,
            context_variables=context_variables,
        )
