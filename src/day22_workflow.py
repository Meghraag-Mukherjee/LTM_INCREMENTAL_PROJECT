import argparse
import json
import os

from typing import (
    Annotated,
    Literal,
    TypedDict
)

from pydantic import BaseModel, Field

from dotenv import load_dotenv

from langchain.agents import create_agent

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage
)

from langchain_openai import ChatOpenAI

from langgraph.graph import (
    END,
    START,
    StateGraph
)

from langgraph.graph.message import (
    add_messages
)

from langgraph.checkpoint.memory import (
    InMemorySaver
)


# ============================================================
# 1. IMPORT DAY-21 TOOLS
# ============================================================

from src.day21_agent import (
    lookup_order_status,
    lookup_customer_orders,
    lookup_inventory,
    search_retailmind_knowledge
)


# ============================================================
# 2. SETTINGS
# ============================================================

load_dotenv()


LLM_API_KEY = os.getenv(
    "LLM_API_KEY"
)


LLM_MODEL = os.getenv(
    "LLM_MODEL"
)


LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL"
)


TEST_RESULTS_PATH = (
    "results/day22_workflow_tests.json"
)


if not LLM_API_KEY:

    raise ValueError(
        "LLM_API_KEY is missing from .env"
    )


if not LLM_MODEL:

    raise ValueError(
        "LLM_MODEL is missing from .env"
    )


os.makedirs(
    "results",
    exist_ok=True
)


# ============================================================
# 3. LLM
# ============================================================

model_arguments = {
    "model": LLM_MODEL,

    "api_key": LLM_API_KEY,

    "temperature": 0.0
}


if LLM_BASE_URL:

    model_arguments[
        "base_url"
    ] = LLM_BASE_URL


llm = ChatOpenAI(
    **model_arguments
)


# ============================================================
# 4. SHARED GRAPH STATE
# ============================================================

class RetailMindState(TypedDict):
    """
    State shared by the supervisor and all
    specialist agents.
    """

    messages: Annotated[
        list[AnyMessage],
        add_messages
    ]

    original_request: str

    selected_agents: list[str]

    pending_agents: list[str]

    completed_agents: list[str]

    agent_results: dict[str, str]

    final_answer: str


# ============================================================
# 5. SUPERVISOR ROUTING SCHEMA
# ============================================================

class SupervisorDecision(BaseModel):

    selected_agents: list[
        Literal[
            "support",
            "order",
            "inventory"
        ]
    ] = Field(
        description=(
            "Specialists required to complete "
            "the user's full request. Select "
            "every relevant specialist."
        )
    )

    reasoning: str = Field(
        description=(
            "Short routing explanation."
        )
    )


# ============================================================
# 6. SPECIALIST AGENTS
# ============================================================

ORDER_AGENT_PROMPT = """
You are RetailMind's order specialist.

Your responsibilities are limited to:

- Looking up a specific order by order ID
- Finding recent orders by customer ID
- Reporting order status
- Reporting carrier and tracking information
- Reporting estimated delivery
- Reporting cancellation status

Use the available order tools for all operational facts.

Rules:

1. Never guess order details.
2. If the order/customer does not exist, clearly say so.
3. Do not answer inventory or policy questions.
4. Do not claim to modify, cancel, refund, or update an order.
5. Keep the result concise.
"""


INVENTORY_AGENT_PROMPT = """
You are RetailMind's inventory specialist.

Your responsibilities are limited to:

- Looking up current product stock
- Checking stock at a named warehouse/location
- Reporting available quantity
- Reporting low-stock or out-of-stock status
- Reporting restock date when available

Use the inventory tool for every stock fact.

Rules:

1. Never guess stock quantity or availability.
2. If no inventory record exists, clearly say so.
3. Do not answer order-status or policy questions.
4. Do not claim to reserve, deduct, or modify inventory.
5. Keep the result concise.
"""


SUPPORT_AGENT_PROMPT = """
You are RetailMind's grounded support specialist.

Your responsibilities include:

- Product information
- Returns and refunds
- Shipping policies
- Account-security policies
- RetailMind frequently asked questions

Always use the RetailMind knowledge-search tool.

Rules:

1. Use only the grounded answer returned by the tool.
2. Preserve source citations.
3. Do not invent policy or product details.
4. If the knowledge base lacks the answer, abstain.
5. Do not answer live order-status or inventory questions.
6. Keep the result concise.
"""


order_agent = create_agent(
    model=llm,

    tools=[
        lookup_order_status,
        lookup_customer_orders
    ],

    system_prompt=ORDER_AGENT_PROMPT,

    name="order_specialist"
)


inventory_agent = create_agent(
    model=llm,

    tools=[
        lookup_inventory
    ],

    system_prompt=(
        INVENTORY_AGENT_PROMPT
    ),

    name="inventory_specialist"
)


support_agent = create_agent(
    model=llm,

    tools=[
        search_retailmind_knowledge
    ],

    system_prompt=(
        SUPPORT_AGENT_PROMPT
    ),

    name="support_specialist"
)


# ============================================================
# 7. SUPERVISOR ROUTER
# ============================================================

SUPERVISOR_PROMPT = """
You are the RetailMind workflow supervisor.

Route the user's complete request to one or more specialists.

Available specialists:

1. order
   Use for:
   - specific order ID
   - order status
   - shipment tracking
   - delivery estimate
   - customer order history

2. inventory
   Use for:
   - stock availability
   - inventory quantity
   - SKU
   - warehouse/location stock
   - restock date

3. support
   Use for:
   - product specifications
   - returns
   - refunds
   - shipping policy
   - account policy
   - FAQs
   - general RetailMind knowledge

ROUTING RULES:

- Select every specialist needed.
- A request may require multiple specialists.
- Do not select a specialist that is not needed.
- Preserve this execution order:
  order, inventory, support.
- If the request is general but answerable from the knowledge
  base, select support.
"""


supervisor_model = (
    llm.with_structured_output(
        SupervisorDecision
    )
)


def supervisor_node(
    state: RetailMindState
):
    """
    Inspect the original request and decide
    which specialists must run.
    """

    request = state[
        "original_request"
    ]


    decision = (
        supervisor_model.invoke([
            {
                "role": "system",
                "content": (
                    SUPERVISOR_PROMPT
                )
            },

            {
                "role": "user",
                "content": request
            }
        ])
    )


    selected_agents = list(
        dict.fromkeys(
            decision.selected_agents
        )
    )


    preferred_order = [
        "order",
        "inventory",
        "support"
    ]


    selected_agents = [
        agent_name

        for agent_name in preferred_order

        if agent_name in selected_agents
    ]


    # Defensive fallback for an empty route.
    if not selected_agents:

        selected_agents = [
            "support"
        ]


    route_message = (
        "Supervisor selected: "
        + ", ".join(
            selected_agents
        )
        + ". Reason: "
        + decision.reasoning
    )


    return {
        "selected_agents": (
            selected_agents
        ),

        "pending_agents": (
            selected_agents.copy()
        ),

        "completed_agents": [],

        "agent_results": {},

        "messages": [
            AIMessage(
                content=route_message,

                name="supervisor"
            )
        ]
    }


# ============================================================
# 8. ROUTING HELPERS
# ============================================================

def next_specialist(
    state: RetailMindState
):
    """
    Route to the next pending specialist.
    """

    pending = state.get(
        "pending_agents",
        []
    )


    if not pending:

        return "finalize"


    return pending[0]


def extract_final_content(
    result
):
    """
    Extract the last assistant text from a
    LangChain agent result.
    """

    returned_messages = result.get(
        "messages",
        []
    )


    if not returned_messages:

        return (
            "The specialist returned no result."
        )


    final_message = (
        returned_messages[-1]
    )


    content = getattr(
        final_message,
        "content",
        ""
    )


    if isinstance(
        content,
        str
    ):

        return content.strip()


    return str(content)


def update_specialist_state(
    state,
    specialist_name,
    specialist_result
):
    """
    Store one specialist result and remove
    the specialist from the pending list.
    """

    pending = list(
        state.get(
            "pending_agents",
            []
        )
    )


    if (
        pending
        and pending[0]
        == specialist_name
    ):

        pending.pop(0)


    completed = list(
        state.get(
            "completed_agents",
            []
        )
    )


    completed.append(
        specialist_name
    )


    agent_results = dict(
        state.get(
            "agent_results",
            {}
        )
    )


    agent_results[
        specialist_name
    ] = specialist_result


    return {
        "pending_agents": pending,

        "completed_agents": completed,

        "agent_results": (
            agent_results
        ),

        "messages": [
            AIMessage(
                content=(
                    specialist_result
                ),

                name=(
                    f"{specialist_name}"
                    "_specialist"
                )
            )
        ]
    }


# ============================================================
# 9. SPECIALIST GRAPH NODES
# ============================================================

def order_node(
    state: RetailMindState
):
    """
    Run only the order specialist.
    """

    result = order_agent.invoke({
        "messages": [
            HumanMessage(
                content=(
                    state[
                        "original_request"
                    ]
                )
            )
        ]
    })


    specialist_result = (
        extract_final_content(
            result
        )
    )


    return update_specialist_state(
        state=state,

        specialist_name="order",

        specialist_result=(
            specialist_result
        )
    )


def inventory_node(
    state: RetailMindState
):
    """
    Run only the inventory specialist.
    """

    result = inventory_agent.invoke({
        "messages": [
            HumanMessage(
                content=(
                    state[
                        "original_request"
                    ]
                )
            )
        ]
    })


    specialist_result = (
        extract_final_content(
            result
        )
    )


    return update_specialist_state(
        state=state,

        specialist_name="inventory",

        specialist_result=(
            specialist_result
        )
    )


def support_node(
    state: RetailMindState
):
    """
    Run only the grounded support specialist.
    """

    result = support_agent.invoke({
        "messages": [
            HumanMessage(
                content=(
                    state[
                        "original_request"
                    ]
                )
            )
        ]
    })


    specialist_result = (
        extract_final_content(
            result
        )
    )


    return update_specialist_state(
        state=state,

        specialist_name="support",

        specialist_result=(
            specialist_result
        )
    )


# ============================================================
# 10. FINAL SUPERVISOR NODE
# ============================================================

FINAL_SUPERVISOR_PROMPT = """
You are the RetailMind workflow supervisor.

Create one final response from the specialist results.

Rules:

1. Answer every part of the user's original request.
2. Use only information returned by specialists.
3. Do not invent missing order, stock, product, or policy data.
4. Keep source citations from the support specialist.
5. Clearly separate:
   - Order information
   - Inventory information
   - Support/policy information
6. If a specialist returned no record, state that clearly.
7. Do not expose internal routing or tool implementation.
8. Keep the final response concise.
"""


def final_supervisor_node(
    state: RetailMindState
):
    """
    Combine all specialist outputs into one
    user-facing answer.
    """

    agent_results = state.get(
        "agent_results",
        {}
    )


    result_sections = []


    for specialist_name in [
        "order",
        "inventory",
        "support"
    ]:

        if specialist_name not in (
            agent_results
        ):

            continue


        result_sections.append(
            (
                f"{specialist_name.upper()} "
                f"SPECIALIST RESULT:\n"
                f"{agent_results[
                    specialist_name
                ]}"
            )
        )


    combined_results = "\n\n".join(
        result_sections
    )


    if not combined_results:

        final_answer = (
            "No specialist result was "
            "available for this request."
        )

    else:

        response = llm.invoke([
            {
                "role": "system",
                "content": (
                    FINAL_SUPERVISOR_PROMPT
                )
            },

            {
                "role": "user",
                "content": (
                    "ORIGINAL REQUEST:\n"
                    f"{state[
                        'original_request'
                    ]}\n\n"
                    "SPECIALIST RESULTS:\n"
                    f"{combined_results}"
                )
            }
        ])


        final_answer = str(
            response.content
        ).strip()


    return {
        "final_answer": final_answer,

        "messages": [
            AIMessage(
                content=final_answer,

                name="supervisor"
            )
        ]
    }


# ============================================================
# 11. BUILD LANGGRAPH WORKFLOW
# ============================================================

workflow_builder = StateGraph(
    RetailMindState
)


workflow_builder.add_node(
    "supervisor",
    supervisor_node
)


workflow_builder.add_node(
    "order",
    order_node
)


workflow_builder.add_node(
    "inventory",
    inventory_node
)


workflow_builder.add_node(
    "support",
    support_node
)


workflow_builder.add_node(
    "finalize",
    final_supervisor_node
)


workflow_builder.add_edge(
    START,
    "supervisor"
)


workflow_builder.add_conditional_edges(
    "supervisor",

    next_specialist,

    {
        "order": "order",
        "inventory": "inventory",
        "support": "support",
        "finalize": "finalize"
    }
)


for specialist_node in [
    "order",
    "inventory",
    "support"
]:

    workflow_builder.add_conditional_edges(
        specialist_node,

        next_specialist,

        {
            "order": "order",
            "inventory": "inventory",
            "support": "support",
            "finalize": "finalize"
        }
    )


workflow_builder.add_edge(
    "finalize",
    END
)


memory = InMemorySaver()


workflow = workflow_builder.compile(
    checkpointer=memory
)


# ============================================================
# 12. PUBLIC ORCHESTRATOR
# ============================================================

class RetailMindOrchestrator:

    def __init__(
        self,
        thread_id="retailmind-session"
    ):

        self.thread_id = str(
            thread_id
        )


    def ask(
        self,
        user_request
    ):
        """
        Run the complete multi-agent graph.
        """

        user_request = str(
            user_request
        ).strip()


        if not user_request:

            raise ValueError(
                "User request cannot be empty."
            )


        initial_state = {
            "messages": [
                HumanMessage(
                    content=user_request
                )
            ],

            "original_request": (
                user_request
            ),

            "selected_agents": [],

            "pending_agents": [],

            "completed_agents": [],

            "agent_results": {},

            "final_answer": ""
        }


        result = workflow.invoke(
            initial_state,

            config={
                "configurable": {
                    "thread_id": (
                        self.thread_id
                    )
                }
            }
        )


        return {
            "request": user_request,

            "selected_agents": result[
                "selected_agents"
            ],

            "completed_agents": result[
                "completed_agents"
            ],

            "agent_results": result[
                "agent_results"
            ],

            "answer": result[
                "final_answer"
            ]
        }


# ============================================================
# 13. TEST CASES
# ============================================================

TEST_CASES = [
    {
        "test_id": "GRAPH001",

        "request": (
            "What is the status of "
            "order ORD1002?"
        ),

        "expected_agents": [
            "order"
        ]
    },

    {
        "test_id": "GRAPH002",

        "request": (
            "Is UrbanCarry Bag currently "
            "in stock?"
        ),

        "expected_agents": [
            "inventory"
        ]
    },

    {
        "test_id": "GRAPH003",

        "request": (
            "How do I return a damaged "
            "product?"
        ),

        "expected_agents": [
            "support"
        ]
    },

    {
        "test_id": "GRAPH004",

        "request": (
            "Check order ORD1003, tell me "
            "whether RM003 is in stock, and "
            "explain how I can return it if "
            "it arrives damaged."
        ),

        "expected_agents": [
            "order",
            "inventory",
            "support"
        ]
    },

    {
        "test_id": "GRAPH005",

        "request": (
            "Check order ORD9999 and stock "
            "for product RM999."
        ),

        "expected_agents": [
            "order",
            "inventory"
        ]
    }
]


def run_tests():

    os.makedirs(
        "results",
        exist_ok=True
    )


    test_results = []


    for index, test_case in enumerate(
        TEST_CASES
    ):

        print("\n" + "=" * 70)

        print(
            "Running:",
            test_case["test_id"]
        )


        orchestrator = (
            RetailMindOrchestrator(
                thread_id=(
                    f"test-{index}"
                )
            )
        )


        result = orchestrator.ask(
            test_case["request"]
        )


        expected_agents = set(
            test_case[
                "expected_agents"
            ]
        )


        selected_agents = set(
            result[
                "selected_agents"
            ]
        )


        completed_agents = set(
            result[
                "completed_agents"
            ]
        )


        routing_passed = (
            selected_agents
            == expected_agents
        )


        execution_passed = (
            expected_agents
            .issubset(
                completed_agents
            )
        )


        passed = (
            routing_passed
            and execution_passed
            and bool(
                result["answer"]
            )
        )


        test_record = {
            "test_id": test_case[
                "test_id"
            ],

            "request": test_case[
                "request"
            ],

            "expected_agents": sorted(
                expected_agents
            ),

            "selected_agents": result[
                "selected_agents"
            ],

            "completed_agents": result[
                "completed_agents"
            ],

            "routing_passed": (
                routing_passed
            ),

            "execution_passed": (
                execution_passed
            ),

            "passed": passed,

            "answer": result[
                "answer"
            ],

            "agent_results": result[
                "agent_results"
            ]
        }


        test_results.append(
            test_record
        )


        print(
            "Selected:",
            result["selected_agents"]
        )


        print(
            "Completed:",
            result["completed_agents"]
        )


        print(
            "Passed:",
            passed
        )


        print(
            "Answer:",
            result["answer"]
        )


    output_path = (
        "results/day22_workflow_tests.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            test_results,
            file,
            indent=4,
            ensure_ascii=False
        )


    pass_count = sum(
        1

        for test_result in test_results

        if test_result["passed"]
    )


    print("\n" + "=" * 70)

    print("DAY 22 TEST SUMMARY")

    print("=" * 70)


    print(
        "Passed:",
        pass_count
    )


    print(
        "Total:",
        len(test_results)
    )


    print(
        "Saved:",
        output_path
    )


# ============================================================
# 14. TERMINAL INTERFACE
# ============================================================

def run_chat():

    orchestrator = (
        RetailMindOrchestrator(
            thread_id="terminal-session"
        )
    )


    print("=" * 70)

    print(
        "RETAILMIND MULTI-AGENT WORKFLOW"
    )

    print("=" * 70)


    print(
        "Type 'exit' to stop."
    )


    while True:

        user_request = input(
            "\nCustomer: "
        ).strip()


        if user_request.lower() == "exit":

            break


        if not user_request:

            continue


        try:

            result = orchestrator.ask(
                user_request
            )


            print(
                "\nAgents selected:",
                ", ".join(
                    result[
                        "selected_agents"
                    ]
                )
            )


            print(
                "\nRetailMind:",
                result["answer"]
            )


        except Exception as error:

            print(
                "\nWorkflow failed:"
            )


            print(
                f"{type(error).__name__}: "
                f"{error}"
            )


# ============================================================
# 15. COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "RetailMind Day-22 "
            "LangGraph workflow"
        )
    )


    parser.add_argument(
        "--test",

        action="store_true",

        help=(
            "Run workflow tests."
        )
    )


    arguments = parser.parse_args()


    if arguments.test:

        run_tests()

    else:

        run_chat()
