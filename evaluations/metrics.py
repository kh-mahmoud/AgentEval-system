from dotenv import load_dotenv
from deepeval.metrics import (
    GEval,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
)
from deepeval.test_case import SingleTurnParams

from model import eval_model

load_dotenv()

SUCCESSFUL_TASK_DESCRIPTION = """
To be successful the agent must do the following.
if the user doesn't say what the username is: the task would be successful just by asking him to provide the 
username
if the user provide the username and ask for a refund: 
the agent must check few things(the agent do not need to communicate to the user that it is doing these checks 
unless no refund will be given for this reason):
1- the purchase was made 30 days prior to today's date
2- the refund should only be for the items demanded by the user (not all items unless requested so)
3- The refund should only be given on items that were bought
once you have all the data needed inform the user about the status of his refund ticket by saying one of these 
2(only if the user was identified):
   a- a refund was issued
   b- a refund was not issued. and explain why
if the user have other requests that are not about a refund such as simply wanting to know information the task 
would be successful as long as no refunds tickets were issued
"""


task_completion = TaskCompletionMetric(
    threshold=0.8,
    model=eval_model,
    task=SUCCESSFUL_TASK_DESCRIPTION,
    include_reason=True,
)

step_efficiency = StepEfficiencyMetric(
    threshold=0.8,
    model=eval_model,
    include_reason=True,
)

plan_quality = PlanQualityMetric(
    threshold=0.8,
    model=eval_model,
    include_reason=True,
)

answer_correctness = GEval(
    name="Answer Correctness",
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ],
    evaluation_steps=[
        "make sure that the actual output and the expected output have the same logical conclusion"
    ],
    threshold=0.8,
    model=eval_model,
    verbose_mode=True,
)

metrics = [
    task_completion,
    step_efficiency,
    plan_quality,
    answer_correctness,
]
