# goal_compiler.py

import json

from goal_specification import GoalSpecification
from goal_conditions import (
    DerivativeEqualsZero,
    SecondDerivativePositive,
    FitsMeasurements,
    EquationSatisfied,
    VariableEliminated,
    EquivalentExpressions,
    SatisfiesEigenvalueEquation,
    AllConditions,
)
from llama_cpp import Llama, LlamaGrammar



# Registry of available goal conditions
CONDITION_CLASSES = {
    "DerivativeEqualsZero": DerivativeEqualsZero,
    "SecondDerivativePositive": SecondDerivativePositive,
    "FitsMeasurements": FitsMeasurements,
    "EquationSatisfied": EquationSatisfied,
    "VariableEliminated": VariableEliminated,
    "EquivalentExpressions": EquivalentExpressions,
    "SatisfiesEigenvalueEquation": SatisfiesEigenvalueEquation,
    "AllConditions": AllConditions,
}


GOALFINDER_PROMPT = """

You are a mathematical goal compiler.
Translate the problem statement into the goal specification language.

Output ONLY:
object_type;goal_condition;target

Rules:

1. Determine the type of the final answer:

- number: a numerical value, root, point, parameter or coordinate.
- function: an explicit mathematical expression depending on variables.
- equation: a mathematical relation or equation.
- eigenstate: an eigenvalue together with its corresponding eigenfunction.

2. Select the appropriate goal condition.

Available goal conditions:

- DerivativeEqualsZero(target)
- SecondDerivativePositive(target)
- EquationSatisfied(equation)
- VariableEliminated(variable)
- EquivalentExpressions(reference)
- FitsMeasurements
- SatisfiesEigenvalueEquation(hamiltonian, ansatz)
- AllConditions(conditions)

Examples:

Problem:
    Find the stationary points of f(x).

Output:
    number;DerivativeEqualsZero(original_function);None

Problem:
    Given H*psi = E*psi, find the eigenvalues and eigenfunctions.

Output:
    eigenstate;SatisfiesEigenvalueEquation(hamiltonian,ansatz);None

"""



grammar = LlamaGrammar.from_string(r"""
root ::= goal

goal ::= type ";" condition ";" constraints

type ::= "number" | "function" | "matrix" | "equation" | "eigenstate"

condition ::= derivative_condition | second_derivative_condition | equation_condition | variable_condition | equivalent_condition | measurements_condition | eigenvalue_condition

derivative_condition ::= "DerivativeEqualsZero(" target ")"
second_derivative_condition ::= "SecondDerivativePositive(" target ")"
equation_condition ::= "EquationSatisfied(" equation ")"
variable_condition ::= "VariableEliminated(" variable ")"
equivalent_condition ::= "EquivalentExpressions(" target ")"
measurements_condition ::= "FitsMeasurements(" dataset ")"
eigenvalue_condition ::= "SatisfiesEigenvalueEquation(" equation "," equation ")"

target ::= "original_function"
equation ::= "eq1" | "eq2" | "eq3"
variable ::= "x" | "y" | "z"
dataset ::= "observations"

constraints ::= "None" | "GroundState"
""")


grammar = LlamaGrammar.from_string(r"""
root ::= goal
goal ::= type ";" condition ";" constraints

type ::= "number" | "function" | "equation" | "eigenstate"

condition ::= "DerivativeEqualsZero(original_function)"
            | "SatisfiesEigenvalueEquation(eq1,eq2)"

constraints ::= "None" | "GroundState"
""")

grammar = LlamaGrammar.from_string(r'''
root ::= "number" | "equation" | "eigenstate"
''')


import re

def parse_goal(text):

    object_type, condition_text, constraint_text = text.strip().split(";")

    conditions = []

    match = re.fullmatch(r"(\w+)\((.*)\)", condition_text)

    if not match:
        raise ValueError(f"Invalid goal condition: {condition_text}")

    name, arguments = match.groups()
    args = [arg.strip() for arg in arguments.split(",")]

    if name not in CONDITION_CLASSES:
        raise ValueError(f"Unknown goal condition: {name}")

    if name == "DerivativeEqualsZero":
        conditions.append(DerivativeEqualsZero(args[0]))

    elif name == "SecondDerivativePositive":
        conditions.append(SecondDerivativePositive(args[0]))

    elif name == "SatisfiesEigenvalueEquation":
        conditions.append(SatisfiesEigenvalueEquation(
            hamiltonian=args[0], ansatz=args[1],
            variable="x", parameters=["alpha", "E"]
        ))

    elif name == "EquationSatisfied":
        conditions.append(EquationSatisfied(args[0]))

    elif name == "VariableEliminated":
        conditions.append(VariableEliminated(args[0]))

    elif name == "EquivalentExpressions":
        conditions.append(EquivalentExpressions(args[0]))

    elif name == "FitsMeasurements":
        raise NotImplementedError("Dataset resolution must be implemented.")

    constraints = [] if constraint_text == "None" else [constraint_text]

    return GoalSpecification(
        object_type=object_type,
        conditions=conditions,
        constraints=constraints
    )

def compile_goal(problem_statement, llm):

    prompt = f"""
    Problem:

    {problem_statement}

    """

    print(GOALFINDER_PROMPT)
    print(prompt)


    llm.reset()

    print("Prompt length:", len(GOALFINDER_PROMPT + prompt))
    print("Grammar:", grammar)
    print("LLM context:", llm.n_ctx())
    print("Starting constrained generation...")

    response = llm.create_completion(
        prompt=GOALFINDER_PROMPT + prompt,
        grammar=grammar,
        max_tokens=100,
        temperature=0,
        echo=False
    )
    response_text = response["choices"][0]["text"]

    print(response_text)

    # returns a GoalSpecification
    return parse_goal(response_text)

if __name__ == "__main__":
    goal = parse_goal("eigenstate;SatisfiesEigenvalueEquation(eq1,eq2);GroundState")

    print(goal.object_type)
    print(type(goal.conditions[0]).__name__)
    print(goal.constraints)
