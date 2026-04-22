import logging
import operator
from dataclasses import dataclass

from omegaconf import DictConfig

logger = logging.getLogger(__name__)

_OPERATORS: dict[str, any] = {
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


@dataclass
class AlertRule:
    name: str
    metric: str
    threshold: float
    operator: str


class AlertEngine:

    def __init__(self, rules: list[AlertRule]) -> None:
        self._rules = rules

    def evaluate(self, metrics: dict) -> list[str]:
        triggered: list[str] = []
        for rule in self._rules:
            value = metrics.get(rule.metric)
            if value is None:
                continue
            op_fn = _OPERATORS.get(rule.operator)
            if op_fn is None:
                continue
            if op_fn(value, rule.threshold):
                msg = (
                    f"Alert '{rule.name}' triggered: "
                    f"{rule.metric}={value} {rule.operator} {rule.threshold}"
                )
                triggered.append(msg)
        return triggered

    def evaluate_and_raise(self, metrics: dict) -> None:
        triggered = self.evaluate(metrics)
        for msg in triggered:
            logger.warning(msg)


def load_rules_from_cfg(cfg: DictConfig) -> list[AlertRule]:
    rules: list[AlertRule] = []
    for rule_cfg in cfg.rules:
        rules.append(
            AlertRule(
                name=rule_cfg.name,
                metric=rule_cfg.metric,
                threshold=float(rule_cfg.threshold),
                operator=rule_cfg.operator,
            )
        )
    return rules
