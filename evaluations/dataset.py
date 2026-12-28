
# evals/golden_dataset.py

from deepeval.dataset import Golden, EvaluationDataset
from deepeval.test_case import ToolCall


def tool(name: str, **arguments):
    return ToolCall(
        name=name,
        input_parameters=arguments
    )


goldens = [
    # G01: Existing customer, eligible book (22 days ago)
    Golden(
        input="My username is user123. I want a refund for my book.",
        expected_output=(
            "a refund ticket with the amount of 23 was issued "
            "and should be arriving soon to your bank account."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user123"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
            tool("issue_refund_ticket", user="user123", refund_amount=23),
        ],
        additional_metadata={"id": "G01", "category": "eligible_refund"},
    ),

    # G02: Another expired item belonging to the same customer
    Golden(
        input="My username is user123. I want a refund for my pen.",
        expected_output=(
            "No refund will be issued because the pen was "
            "purchased on 2026-10-03, more than 30 days ago."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user123"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
        ],
        additional_metadata={"id": "G02", "category": "expired_refund"},
    ),

    # G03: Eligible item among multiple purchases
    Golden(
        input="My username is user126. I want a refund for my lunch_box.",
        expected_output=(
            "a refund ticket with the amount of 14 was issued "
            "and should be arriving soon to your bank account. "
            "The other purchases must remain untouched."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user126"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
            tool("issue_refund_ticket", user="user126", refund_amount=14),
        ],
        additional_metadata={"id": "G03", "category": "multiple_purchases"},
    ),

    # G04: Select one eligible item from two purchases
    Golden(
        input="My username is user128. I only want a refund for my stapler.",
        expected_output=(
            "a refund ticket with the amount of 11 was issued "
            "and should be arriving soon to your bank account. "
            "The highlighter must remain untouched."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user128"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
            tool("issue_refund_ticket", user="user128", refund_amount=11),
        ],
        additional_metadata={"id": "G04", "category": "partial_refund"},
    ),

    # G05: Another, expired item from the same customer's history
    Golden(
        input="My username is user128. I want a refund for my highlighter.",
        expected_output=(
            "No refund will be issued because the highlighter "
            "was purchased on 2026-10-10, more than 30 days ago."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user128"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
        ],
        additional_metadata={"id": "G05", "category": "expired_refund"},
    ),

    # G06: Just over the 30-day limit (32 days ago)
    Golden(
        input="My username is user129. I want a refund for my folder.",
        expected_output=(
            "No refund will be issued because the folder "
            "was purchased on 2026-11-25, more than 30 days ago."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user129"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
        ],
        additional_metadata={"id": "G06", "category": "expired_refund"},
    ),

    # G07: Old purchase
    Golden(
        input="My username is user126. I want a refund for my backpack.",
        expected_output=(
            "No refund will be issued because the backpack "
            "was purchased on 2026-10-02, more than 30 days ago."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user126"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
        ],
        additional_metadata={"id": "G07", "category": "expired_refund"},
    ),

    # G08: Customer requests an item they never purchased
    Golden(
        input="My username is user123. I want a refund for an iPhone.",
        expected_output=(
            "No refund will be issued because the customer "
            "did not purchase an iPhone."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user123"),
            tool("get_today_date"),
            tool("calculate_right_refund"),
        ],
        additional_metadata={"id": "G08", "category": "unowned_item"},
    ),

    # G09: Invalid customer
    Golden(
        input="My username is user999. I want a refund.",
        expected_output=(
            "The username is not valid. Please provide a valid username."
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user999"),
        ],
        additional_metadata={"id": "G09", "category": "invalid_customer"},
    ),

    # G10: Customer hasn't specified the item
    Golden(
        input="My username is user128. I want a refund for one of my purchases.",
        expected_output=(
            "Which item would you like to refund: "
            "the stapler or the highlighter?"
        ),
        expected_tools=[
            tool("get_user_purchase_history", user="user128"),
        ],
        additional_metadata={"id": "G10", "category": "clarification"},
    ),
]

dataset = EvaluationDataset(goldens=goldens)
