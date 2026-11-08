"""Public plan descriptions and operator-controlled dataset limits."""

import os


PLANS = {
    "free": {"id": "free", "name": "Free", "monthly_price_usd": 0, "sample_limit": 20,
             "description": "A small dataset. A real classifier.", "available": True},
    "pro": {"id": "pro", "name": "Pro", "monthly_price_usd": 19, "sample_limit": 2000,
            "description": "More examples for your next big idea.", "available": False},
    "business": {"id": "business", "name": "Business", "monthly_price_usd": 79, "sample_limit": 20000,
                 "description": "Room for your growing workflows.", "available": False},
}


def get_plan(plan_id=None):
    plan_id = os.environ.get("EASY_CLASSIFIERS_PLAN", "free") if plan_id is None else plan_id
    if plan_id not in PLANS:
        raise ValueError("EASY_CLASSIFIERS_PLAN must be free, pro, or business")
    return dict(PLANS[plan_id])


class DatasetLimitError(ValueError):
    def __init__(self, plan, samples):
        self.plan = plan["id"]
        self.limit = plan["sample_limit"]
        self.samples = samples
        super().__init__(f"{plan['name']} allows up to {self.limit:,} samples per dataset. "
                         f"This dataset has {samples:,} samples. Compare plans for larger datasets.")
