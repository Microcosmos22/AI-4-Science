from sympy import *
from llama_cpp import Llama, LlamaGrammar
import json

def differentiate(state, equation, variable):

    expr = state["equations"][equation]["expression"]

    result = diff(expr, Symbol(variable))

    return {
        "expression": result,
        "type": "derivative",
        "variable": variable,
        "parents": [equation],
        "generated_by": "differentiate",
        "description": f"Derivative of {equation}"
    }

def solve_equation(state, equation, variable):

    expr = state["equations"][equation]["expression"]
    variable = Symbol(variable)

    solutions = solve(Eq(expr, 0), variable)

    if len(solutions) == 0:
        raise ValueError("No solution found.")

    if len(solutions) > 1:
        raise NotImplementedError(
            "Multiple solutions not yet supported."
        )

    result = Eq(variable, solutions[0])

    return {
        "expression": result,
        "type": "solution",
        "variable": str(variable),
        "parents": [equation],
        "generated_by": "solve",
        "description": f"Solution of {equation}"
    }

def expand_expression(state, equation):
    expr = state["equations"][equation]["expression"]

    return {
        "expression": expand(expr),
        "type": state["equations"][equation]["type"],
        "variable": state["equations"][equation].get("variable"),
        "parents": [equation],
        "generated_by": "expand",
        "description": f"Expanded {equation}"
    }

def add_equations(state, equation1, equation2):
    e1 = state["equations"][equation1]["expression"]
    e2 = state["equations"][equation2]["expression"]

    e1 = e1.lhs - e1.rhs if isinstance(e1, Eq) else e1
    e2 = e2.lhs - e2.rhs if isinstance(e2, Eq) else e2

    return {
        "expression": simplify(e1 + e2),
        "type": "expression",
        "parents": [equation1, equation2],
        "generated_by": "add_equations",
        "description": f"Added {equation1} and {equation2}"
    }

def collect_expression(state, equation, variable):
    expr = state["equations"][equation]["expression"]

    return {
        "expression": collect(expr, Symbol(variable)),
        "type": state["equations"][equation]["type"],
        "variable": variable,
        "parents": [equation],
        "generated_by": "collect",
        "description": f"Collected {equation} with respect to {variable}"
    }

def factor_expression(state, equation):
    expr = state["equations"][equation]["expression"]

    return {
        "expression": factor(expr),
        "type": state["equations"][equation]["type"],
        "variable": state["equations"][equation].get("variable"),
        "parents": [equation],
        "generated_by": "factor",
        "description": f"Factored {equation}"
    }

def rearrange(state, equation, variable):
    expr = state["equations"][equation]["expression"]
    variable = Symbol(variable)

    solutions = solve(expr, variable)

    if len(solutions) != 1:
        raise ValueError(f"Cannot uniquely rearrange for {variable}")

    return {
        "expression": Eq(variable, solutions[0]),
        "type": "solution",
        "variable": str(variable),
        "parents": [equation],
        "generated_by": "rearrange",
        "description": f"Rearranged {equation} for {variable}"
    }

def simplify_expression(state, equation):

    expr = state["equations"][equation]["expression"]

    result = simplify(expr)

    return {
        "expression": result,
        "type": state["equations"][equation]["type"],
        "variable": state["equations"][equation]["variable"],
        "parents": [equation],
        "generated_by": "simplify",
        "description": f"Simplified {equation}"
    }

def substitute(state, target_eq, substitution_eq):

    target = state["equations"][target_eq]["expression"]
    substitution = state["equations"][substitution_eq]["expression"]

    # Convert solve() output to Eq if necessary
    if isinstance(substitution, list):

        variable = Symbol(state["equations"][substitution_eq]["variable"])

        if len(substitution) != 1:
            raise NotImplementedError(
                "Multiple solutions not yet supported."
            )

        substitution = Eq(variable, substitution[0])

    if not isinstance(substitution, Eq):
        raise ValueError(
            "Substitution node must contain a SymPy Eq object."
        )

    result = target.subs(
        substitution.lhs,
        substitution.rhs
    )

    return {
        "expression": result,
        "type": "expression",
        "parents": [target_eq, substitution_eq],
        "generated_by": "substitute",
        "description": f"Substitute {substitution_eq} into {target_eq}"
    }


OPERATIONS = {
    "differentiate": {
        "inputs": ["equation", "variable"],
        "input_types": [["function", "expression", "equation"]],
        "output_type": "derivative",
        "executor": differentiate
    },
    "solve": {
        "inputs": ["equation", "variable"],
        "input_types": [["equation", "expression", "derivative"]],
        "output_type": "solution",
        "executor": solve_equation
    },
    "simplify": {
        "inputs": ["equation"],
        "input_types": [["function", "expression", "equation", "derivative", "solution"]],
        "output_type": "same",
        "executor": simplify_expression
    },
    "substitute": {
        "inputs": ["target", "substitution"],
        "input_types": [
            ["equation", "expression", "function", "derivative"],
            ["solution", "equation"]
        ],
        "output_type": "expression",
        "executor": substitute
    },
    "rearrange": {
        "inputs": ["equation", "variable"],
        "input_types": [["equation"]],
        "output_type": "equation",
        "executor": rearrange
    },
    "expand": {
        "inputs": ["equation"],
        "input_types": [["expression", "function", "equation"]],
        "output_type": "same",
        "executor": expand_expression
    },
    "factor": {
        "inputs": ["equation"],
        "input_types": [["expression", "function", "equation"]],
        "output_type": "same",
        "executor": factor_expression
    },
    "collect": {
        "inputs": ["equation", "variable"],
        "input_types": [["expression", "function", "equation"]],
        "output_type": "same",
        "executor": collect_expression
    },
    "add_equations": {
        "inputs": ["equation", "equation"],
        "input_types": [
            ["equation", "expression"],
            ["equation", "expression"]
        ],
        "output_type": "equation",
        "executor": add_equations
    }
}
