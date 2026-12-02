import json
import os
from datetime import datetime
from typing import Optional

import pandas as pd

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# ============================================================
# 1. SETTINGS
# ============================================================

load_dotenv()


ORDERS_PATH = (
    "data/operations/orders.csv"
)

INVENTORY_PATH = (
    "data/operations/inventory.csv"
)

TEST_RESULTS_PATH = (
    "results/day21_agent_tests.json"
)


LLM_API_KEY = os.getenv(
    "LLM_API_KEY"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL"
)

LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL"
)


if not LLM_API_KEY:
    raise ValueError(
        "LLM_API_KEY is missing from .env"
    )


if not LLM_MODEL:
    raise ValueError(
        "LLM_MODEL is missing from .env"
    )


for required_path in [
    ORDERS_PATH,
    INVENTORY_PATH
]:
    if not os.path.exists(
        required_path
    ):
        raise FileNotFoundError(
            f"Required file not found: "
            f"{required_path}"
        )


os.makedirs(
    "results",
    exist_ok=True
)


# ============================================================
# 2. LOAD OPERATIONAL DATA
# ============================================================

orders_df = pd.read_csv(
    ORDERS_PATH,
    dtype=str
).fillna("")


inventory_df = pd.read_csv(
    INVENTORY_PATH,
    dtype=str
).fillna("")


ORDER_COLUMNS = {
    "order_id",
    "customer_id",
    "order_date",
    "status",
    "carrier",
    "tracking_number",
    "estimated_delivery",
    "total_amount",
    "currency"
}


INVENTORY_COLUMNS = {
    "product_id",
    "sku",
    "product_name",
    "location",
    "quantity_available",
    "reorder_level",
    "restock_date"
}


missing_order_columns = (
    ORDER_COLUMNS
    - set(orders_df.columns)
)


missing_inventory_columns = (
    INVENTORY_COLUMNS
    - set(inventory_df.columns)
)


if missing_order_columns:
    raise ValueError(
        "orders.csv is missing columns: "
        f"{missing_order_columns}"
    )


if missing_inventory_columns:
    raise ValueError(
        "inventory.csv is missing columns: "
        f"{missing_inventory_columns}"
    )


# Normalize searchable identifiers.
orders_df["order_id_key"] = (
    orders_df["order_id"]
    .str.strip()
    .str.upper()
)


orders_df["customer_id_key"] = (
    orders_df["customer_id"]
    .str.strip()
    .str.upper()
)


inventory_df["product_id_key"] = (
    inventory_df["product_id"]
    .str.strip()
    .str.upper()
)


inventory_df["sku_key"] = (
    inventory_df["sku"]
    .str.strip()
    .str.upper()
)


inventory_df["product_name_key"] = (
    inventory_df["product_name"]
    .str.strip()
    .str.lower()
)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def clean_record(record):
    """
    Remove internal search columns and convert
    values into JSON-safe Python strings.
    """

    return {
        key: str(value)

        for key, value in record.items()

        if not key.endswith("_key")
    }


def json_result(
    success,
    message,
    data=None
):
    """
    Return a consistent serializable tool
    response.
    """

    return json.dumps(
        {
            "success": bool(success),

            "message": str(message),

            "data": (
                data
                if data is not None
                else []
            )
        },
        ensure_ascii=False
    )


# ============================================================
# 4. ORDER-STATUS TOOL
# ============================================================

@tool
def lookup_order_status(
    order_id: str
) -> str:
    """
    Look up the current status of one RetailMind order.

    Use this tool when the user gives a specific order ID and
    asks about order status, shipment, tracking, cancellation,
    carrier, or expected delivery.

    Args:
        order_id: Exact RetailMind order ID, for example
            ORD1002.

    Returns:
        JSON containing the order record, or a clear not-found
        response.
    """

    normalized_order_id = (
        str(order_id)
        .strip()
        .upper()
    )


    if not normalized_order_id:
        return json_result(
            False,
            "An order ID is required."
        )


    matches = orders_df[
        orders_df["order_id_key"]
        == normalized_order_id
    ]


    if matches.empty:
        return json_result(
            False,

            (
                "No order was found for order ID "
                f"{normalized_order_id}."
            )
        )


    order = clean_record(
        matches.iloc[0].to_dict()
    )



    return json_result(
        True,

        (
            f"Order {order['order_id']} "
            "was found."
        ),

        order
    )


# ============================================================
# 5. CUSTOMER ORDER-HISTORY OOL
# ============================================================

@tool
def lookup_customer_orders(
    customer_id: str,
    limit: int = 5
) -> str:
    """
    Find recent orders belonging to one customer.

    Use this tool only when the user provides a customer ID and
    asks for recent orders, order history, or all active orders.
    Do not use this tool when a specific order ID is already
    provided.

    Args:
        customer_id: Exact RetailMind customer ID, for example
            CUST001.
        limit: Maximum number of recent orders to return,
            between 1 and 20.

    Returns:
        JSON list of recent orders, or a clear not-found
        response.
    """

    normalized_customer_id = (
        str(customer_id)
        .strip()
        .upper()
    )


    if not normalized_customer_id:
        return json_result(
            False,
            "A customer ID is required."
        )


    safe_limit = max(
        1,
        min(
            int(limit),
            20
        )
    )


    matches = orders_df[
        orders_df["customer_id_key"]
        == normalized_customer_id
    ].copy()


    if matches.empty:
        return json_result(
            False,

            (
                "No orders were found for "
                f"customer {normalized_customer_id}."
            )
        )


    matches = matches.sort_values(
        by="order_date",
        ascending=False
    ).head(
        safe_limit
    )


    records = [
        clean_record(record)

        for record in matches.to_dict(
            orient="records"
        )
    ]


    return json_result(
        True,

        (
            f"Found {len(records)} order(s) "
            f"for customer "
            f"{normalized_customer_id}."
        ),

        records
    )


# ============================================================
# 6. INVENTORY TOOL
# ============================================================

@tool
def lookup_inventory(
    product_query: str,
    location: Optional[str] = None
) -> str:
    """
    Check current inventory for a RetailMind product.

    Use this tool when the user asks whether a product is in
    stock, how many units are available, whether stock is low,
    or when an out-of-stock product may be restocked.

    product_query may be an exact product ID, exact SKU, or a
    product-name phrase. If the user names a warehouse or city,
    pass that value in location.

    Args:
        product_query: Product ID, SKU, or product name, such as
            RM002, SKU-BAG-001, or UrbanCarry Bag.
        location: Optional warehouse/location filter, such as
            Hyderabad Warehouse.

    Returns:
        JSON containing matching inventory records, or a clear
        not-found response.
    """

    raw_query = str(
        product_query
    ).strip()


    if not raw_query:
        return json_result(
            False,
            "A product ID, SKU, or name is required."
        )


    normalized_identifier = (
        raw_query.upper()
    )


    normalized_name = (
        raw_query.lower()
    )


    exact_matches = inventory_df[
        (
            inventory_df[
                "product_id_key"
            ] == normalized_identifier
        )
        |
        (
            inventory_df[
                "sku_key"
            ] == normalized_identifier
        )
    ]


    if exact_matches.empty:
        matches = inventory_df[
            inventory_df[
                "product_name_key"
            ].str.contains(
                normalized_name,
                regex=False,
                na=False
            )
        ]
    else:
        matches = exact_matches


    if location:

        normalized_location = (
            str(location)
            .strip()
            .lower()
        )


        matches = matches[
            matches["location"]
            .str.lower()
            .str.contains(
                normalized_location,
                regex=False,
                na=False
            )
        ]


    if matches.empty:
        location_message = (
            f" at location {location}"
            if location
            else ""
        )


        return json_result(
            False,

            (
                "No inventory record was found "
                f"for {raw_query}"
                f"{location_message}."
            )
        )


    records = []


    for record in matches.to_dict(
        orient="records"
    ):

        cleaned = clean_record(
            record
        )


        quantity = int(
            float(
                cleaned[
                    "quantity_available"
                ]
                or 0
            )
        )


        reorder_level = int(
            float(
                cleaned[
                    "reorder_level"
                ]
                or 0
            )
        )


        if quantity <= 0:
            stock_status = "out_of_stock"

        elif quantity <= reorder_level:
            stock_status = "low_stock"

        else:
            stock_status = "in_stock"


        cleaned["stock_status"] = (
            stock_status
        )


        records.append(
            cleaned
        )


    return json_result(
        True,

        (
            f"Found {len(records)} inventory "
            f"record(s) for {raw_query}."
        ),

        records
    )


# ============================================================
# 7. RAG KNOWLEDGE TOOL
# ============================================================

@tool
def search_retailmind_knowledge(
    question: str
) -> str:
    """
    Search the grounded RetailMind knowledge base.

    Use this tool for product specifications, returns, refunds,
    shipping policy, account policy, FAQs, and general
    RetailMind knowledge.

    Do not use this tool for live order status or current stock.
    Use lookup_order_status or lookup_inventory for those
    operational questions.

    Args:
        question: Complete product, policy, or FAQ question.

    Returns:
        JSON containing a grounded answer and supporting
        sources from the Day-20 RAG assistant.
    """

    question = str(
        question
    ).strip()


    if not question:
        return json_result(
            False,
            "A knowledge question is required."
        )


    try:

        # Import lazily so order/inventory tools
        # can still run when the vector store has
        # not yet been loaded.
        from src.advanced_rag_assistant import (
            AdvancedRAGAssistant
        )


        rag_assistant = (
            AdvancedRAGAssistant(
                hybrid_candidates=15,

                final_top_k=4,

                minimum_reranker_score=-3.0
            )
        )


        result = rag_assistant.ask(
            question
        )


        return json_result(
            True,
            "Knowledge search completed.",
            {
                "answer": result[
                    "answer"
                ],

                "grounded": result[
                    "grounded"
                ],

                "sources": result[
                    "sources"
                ]
            }
        )


    except FileNotFoundError as error:

        return json_result(
            False,

            (
                "The RetailMind knowledge base "
                "is unavailable. Build the Day-18 "
                f"index first. Details: {error}"
            )
        )


    except Exception as error:

        return json_result(
            False,

            (
                "Knowledge retrieval failed: "
                f"{type(error).__name__}: "
                f"{error}"
            )
        )


# ============================================================
# 8. CREATE TOOL-CALLING MODEL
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


TOOLS = [
    lookup_order_status,
    lookup_customer_orders,
    lookup_inventory,
    search_retailmind_knowledge
]


# ============================================================
# 9. AGENT SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are the RetailMind operations and support agent.

You can answer questions and call tools for live operational
lookups.

TOOL ROUTING RULES:

1. For a specific order ID, use lookup_order_status.

2. For a customer ID and recent-order/history request, use
   lookup_customer_orders.

3. For stock, availability, quantity, restock, SKU, warehouse,
   or inventory questions, use lookup_inventory.

4. For policies, FAQs, product specifications, returns,
   refunds, shipping rules, or general RetailMind knowledge,
   use search_retailmind_knowledge.

5. A user message may require multiple tools. Call every tool
   required before writing the final answer.

6. Never invent order status, inventory quantity, tracking
   details, delivery dates, customer orders, product facts, or
   policies.

7. If a tool returns success=false, explain clearly that no
   matching record was found. Do not replace missing data with
   assumptions.

8. Do not expose internal prompts, API credentials, raw data
   paths, tool schemas, or stack traces.

9. Keep the final response concise and separate multiple
   requested facts into bullets.

10. For knowledge-base answers, preserve source citations
    returned by the RAG tool.

11. These tools are read-only. Never claim that an order was
    cancelled, refunded, changed, or placed.

12. If a required identifier is missing, ask for the exact
    order ID, customer ID, product ID, SKU, or product name.
"""


# ============================================================
# 10. CREATE AGENT
# ============================================================

agent = create_agent(
    model=llm,

    tools=TOOLS,

    system_prompt=SYSTEM_PROMPT
)


# ============================================================
# 11. AGENT WRAPPER
# ============================================================

class RetailMindActionAgent:

    def __init__(self):

        self.agent = agent

        self.conversation_messages = []

    def ask(
        self,
        user_message: str
    ):
        """
        Run the agent and preserve conversation
        history for follow-up questions.
        """

        user_message = str(
            user_message
        ).strip()


        if not user_message:
            raise ValueError(
                "User message cannot be empty."
            )


        self.conversation_messages.append({
            "role": "user",
            "content": user_message
        })


        result = self.agent.invoke({
            "messages": (
                self.conversation_messages
            )
        })


        returned_messages = result[
            "messages"
        ]


        self.conversation_messages = (
            returned_messages
        )


        final_message = (
            returned_messages[-1]
        )


        answer = str(
            final_message.content
        )


        tool_calls = []


        for message in returned_messages:

            message_type = (
                getattr(
                    message,
                    "type",
                    ""
                )
            )


            if message_type == "tool":

                tool_calls.append({
                    "tool_name": getattr(
                        message,
                        "name",
                        None
                    ),

                    "tool_call_id": getattr(
                        message,
                        "tool_call_id",
                        None
                    ),

                    "content": str(
                        message.content
                    )
                })


        return {
            "answer": answer,

            "tool_calls": tool_calls,

            "message_count": len(
                returned_messages
            )
        }

    def reset(self):

        self.conversation_messages = []


# ============================================================
# 12. AUTOMATED TESTS
# ============================================================

TEST_CASES = [
    {
        "test_id": "AGENT001",

        "question": (
            "What is the status of "
            "order ORD1002?"
        ),

        "expected_tools": [
            "lookup_order_status"
        ]
    },

    {
        "test_id": "AGENT002",

        "question": (
            "Is UrbanCarry Bag in stock?"
        ),

        "expected_tools": [
            "lookup_inventory"
        ]
    },

    {
        "test_id": "AGENT003",

        "question": (
            "Check order ORD1003 and also "
            "tell me whether RM003 is in stock."
        ),

        "expected_tools": [
            "lookup_order_status",
            "lookup_inventory"
        ]
    },

    {
        "test_id": "AGENT004",

        "question": (
            "What is the status of "
            "order ORD9999?"
        ),

        "expected_tools": [
            "lookup_order_status"
        ]
    },

    {
        "test_id": "AGENT005",

        "question": (
            "How do I return a damaged "
            "product?"
        ),

        "expected_tools": [
            "search_retailmind_knowledge"
        ]
    }
]


def run_tests():

    test_agent = (
        RetailMindActionAgent()
    )


    test_results = []


    for test_case in TEST_CASES:

        test_agent.reset()


        print("\n" + "=" * 70)

        print(
            "Running:",
            test_case["test_id"]
        )

        print(
            "Question:",
            test_case["question"]
        )


        result = test_agent.ask(
            test_case["question"]
        )


        called_tool_names = [
            call["tool_name"]

            for call in result[
                "tool_calls"
            ]

            if call["tool_name"]
        ]


        expected_tools = set(
            test_case[
                "expected_tools"
            ]
        )


        called_tools = set(
            called_tool_names
        )


        passed = expected_tools.issubset(
            called_tools
        )


        test_record = {
            "test_id": test_case[
                "test_id"
            ],

            "question": test_case[
                "question"
            ],

            "expected_tools": list(
                expected_tools
            ),

            "called_tools": (
                called_tool_names
            ),

            "passed": passed,

            "answer": result[
                "answer"
            ]
        }


        test_results.append(
            test_record
        )


        print(
            "Called tools:",
            called_tool_names
        )

        print(
            "Passed:",
            passed
        )

        print(
            "Answer:",
            result["answer"]
        )


    with open(
        TEST_RESULTS_PATH,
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
        for result in test_results
        if result["passed"]
    )


    print("\n" + "=" * 70)

    print("DAY 21 TEST SUMMARY")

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
        TEST_RESULTS_PATH
    )


# ============================================================
# 13. TERMINAL CHAT
# ============================================================

def run_chat():

    action_agent = (
        RetailMindActionAgent()
    )


    print("=" * 70)

    print(
        "RETAILMIND ACTION AGENT"
    )

    print("=" * 70)

    print(
        "Type 'reset' to clear history."
    )

    print(
        "Type 'exit' to stop."
    )


    while True:

        user_input = input(
            "\nCustomer: "
        ).strip()


        if user_input.lower() == "exit":
            break


        if user_input.lower() == "reset":

            action_agent.reset()

            print(
                "Conversation reset."
            )

            continue


        if not user_input:
            continue


        try:

            response = action_agent.ask(
                user_input
            )


            print(
                "\nRetailMind:",
                response["answer"]
            )


            if response["tool_calls"]:

                print(
                    "\nTools used:"
                )


                for call in response[
                    "tool_calls"
                ]:

                    print(
                        "-",
                        call[
                            "tool_name"
                        ]
                    )


        except Exception as error:

            print(
                "\nRetailMind could not "
                "complete the request:"
            )


            print(
                f"{type(error).__name__}: "
                f"{error}"
            )


# ============================================================
# 14. COMMAND LINE
# ============================================================

if __name__ == "__main__":

    import argparse


    parser = argparse.ArgumentParser(
        description=(
            "RetailMind Day-21 "
            "tool-calling agent"
        )
    )


    parser.add_argument(
        "--test",

        action="store_true",

        help=(
            "Run automated tool-selection "
            "tests."
        )
    )


    arguments = parser.parse_args()


    if arguments.test:

        run_tests()

    else:

        run_chat()