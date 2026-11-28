# goal_conditions.py
import sympy as sp
from abc import ABC, abstractmethod


class GoalCondition:

    def evaluate(self, candidate, state):
        raise NotImplementedError


class FitsMeasurements(GoalCondition):
    """
    Candidate predicts outputs y=f(x).

    x and y may be vectors of arbitrary dimension.

    Notice that (x_i, y_i) can naturally be

    x_i ∈ R^m
    y_i ∈ R^n

    so this covers

    scalar regression
    multivariate regression
    trajectories
    PDE snapshots
    robot trajectories
    astronomical observations

    without changing anything.
    """

    def __init__(self, measurements, tolerance=None):
        self.measurements = measurements
        self.tolerance = tolerance

    def evaluate(self, candidate, state):

        residuals = []

        for x_i, y_i in self.measurements:

            y_pred = candidate(x_i)

            residuals.append(y_pred - y_i)

        variance_residual = variance(residuals)

        score = variance_residual

        if self.tolerance is None:
            success = False

        else:
            success = variance_residual <= self.tolerance

        return success, score

class EquationSatisfied(GoalCondition):

    def __init__(self, equation, tolerance=1e-10):
        self.equation = equation
        self.tolerance = tolerance

    def evaluate(self, candidate, state):
        expr = candidate["node"]["expression"]
        reference = state["equations"][self.equation]["expression"]

        residual = expr.lhs - expr.rhs if isinstance(expr, Eq) else expr
        residual = simplify(residual.subs(reference.lhs, reference.rhs)) if isinstance(reference, Eq) else simplify(residual)

        success = residual == 0
        return success, 0 if success else float("inf")

class VariableEliminated(GoalCondition):

    def __init__(self, variable):
        self.variable = Symbol(variable)

    def evaluate(self, candidate, state):
        expr = candidate["node"]["expression"]
        success = self.variable not in expr.free_symbols

        return success, 0 if success else 1

class EquivalentExpressions(GoalCondition):

    def __init__(self, reference):
        self.reference = sympify(reference)

    def evaluate(self, candidate, state):
        expr = candidate["node"]["expression"]

        if isinstance(expr, Eq):
            expr = expr.lhs - expr.rhs

        difference = simplify(expr - self.reference)
        success = difference == 0

        return success, 0 if success else 1


class SatisfiesDifferentialEquation(GoalCondition):
    """
    Checks whether a candidate parameter solution satisfies:

        H(Phi) = E*Phi

    The Hamiltonian and Ansatz are retrieved from state["equations"].
    The candidate must contain the parameter assignments.
    """

    def __init__(self, hamiltonian, ansatz, variable, parameters, tolerance=1e-10):
        self.hamiltonian = hamiltonian
        self.ansatz = ansatz
        self.variable = sp.Symbol(variable) if isinstance(variable, str) else variable
        self.parameters = parameters
        self.tolerance = tolerance

    def evaluate(self, candidate, state):

        equations = state["equations"]

        H = equations[self.hamiltonian]["expression"]
        ansatz = equations[self.ansatz]["expression"]

        if not isinstance(H, sp.Equality) or not isinstance(ansatz, sp.Equality):
            return False, float("inf")

        # Retrieve candidate parameter assignments
        node = candidate["node"]
        assignments = node.get("solution", {})

        if not assignments:
            return False, float("inf")

        # Convert string keys into SymPy symbols if necessary
        assignments = {
            sp.Symbol(k) if isinstance(k, str) else k: v
            for k, v in assignments.items()
        }

        # Substitute the Ansatz into the Hamiltonian
        residual = (H.lhs - H.rhs).subs(ansatz.lhs, ansatz.rhs).doit()
        residual = sp.simplify(residual)

        # Divide out the nonzero wavefunction
        reduced = sp.simplify(residual / ansatz.rhs)

        # Extract independent coefficient equations
        try:
            polynomial = sp.Poly(sp.expand(reduced), self.variable)
        except sp.PolynomialError:
            return False, float("inf")

        coefficients = polynomial.all_coeffs()

        # Apply candidate parameter values
        remaining = [sp.simplify(c.subs(assignments)) for c in coefficients]

        # Check whether all coefficients vanish
        success = all(c == 0 for c in remaining)

        score = sum(float(abs(c.evalf())) for c in remaining) if not success else 0.0

        return success, score


class AllConditions(GoalCondition):

    def __init__(self, conditions):
        self.conditions = conditions

    def evaluate(self, candidate, state):
        results = [c.evaluate(candidate, state) for c in self.conditions]
        success = all(result[0] for result in results)

        return success

class DerivativeEqualsZero(GoalCondition):

    def __init__(self, target):
        self.target = target

    def evaluate(self, candidate, state):

        node = candidate["node"]

        # Must be a solution
        if node["type"] != "solution":
            return False

        # It must come from a derivative equation
        parents = node.get("parents", [])

        for parent_id in parents:

            parent = state["equations"][parent_id]

            if parent["type"] == "derivative":
                return True, 0

        return False, 1


class SecondDerivativePositive(GoalCondition):

    def __init__(self, target):
        self.target = target

    def evaluate(self, candidate, state):

        solution = candidate["node"]["expression"]

        x = solution.rhs

        function = state["equations"]["eq1"]

        second = diff(
            function["expression"],
            function["variable"],
            2
        )

        value = second.subs(
            function["variable"],
            x
        )

        return value > 0, 0
