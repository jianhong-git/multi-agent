"""Client profile data models."""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class ClientProfile(BaseModel):
    """Profile representing a financial advisory client."""

    name: str = Field(default="", description="Client's full name")
    age: int = Field(default=30, ge=18, le=120, description="Client age in years")
    risk_tolerance: str = Field(default="medium", description="Risk tolerance: low, medium, or high")
    annual_income: float = Field(default=0.0, ge=0, description="Annual income in USD")
    current_assets: Dict[str, float] = Field(
        default_factory=dict, description="Current asset holdings"
    )
    goals: List[str] = Field(default_factory=list, description="Financial goals list")
    investment_horizon_years: Optional[int] = Field(
        default=None, ge=1, le=50, description="Investment time horizon in years"
    )
    monthly_savings: Optional[float] = Field(
        default=None, ge=0, description="Monthly savings amount"
    )

    @field_validator("risk_tolerance")
    @classmethod
    def validate_risk_tolerance(cls, v: str) -> str:
        allowed = {"low", "medium", "high"}
        if v.lower() not in allowed:
            raise ValueError(f"risk_tolerance must be one of {allowed}, got '{v}'")
        return v.lower()

    @field_validator("goals")
    @classmethod
    def validate_goals(cls, v: List[str]) -> List[str]:
        return [g.strip().lower() for g in v if g.strip()]

    @model_validator(mode="after")
    def set_investment_horizon(self) -> "ClientProfile":
        if self.investment_horizon_years is None:
            # Default: years until typical retirement at 65
            self.investment_horizon_years = max(1, 65 - self.age)
        return self

    @property
    def total_assets(self) -> float:
        """Sum of all current asset values."""
        return sum(self.current_assets.values())

    @property
    def profile_summary(self) -> str:
        """Human-readable one-line summary."""
        return (
            f"{self.name or 'Client'} | Age: {self.age} | Risk: {self.risk_tolerance} | "
            f"Income: ${self.annual_income:,.0f} | Assets: ${self.total_assets:,.0f}"
        )
