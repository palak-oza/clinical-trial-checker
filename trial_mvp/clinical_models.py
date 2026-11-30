"""Pydantic schemas for extracted registry eligibility and guarded decisions."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# Single source of truth for the population groups the checker understands (field name -> label).
POPULATION_GROUPS: dict[str, str] = {
    "pregnancy": "Pregnancy",
    "breastfeeding": "Breastfeeding",
    "kidney_impairment": "Kidney impairment",
    "liver_impairment": "Liver impairment",
    "allergy": "Allergy / hypersensitivity",
    "cancer": "Cancer / malignancy",
    "immunocompromised": "Immunocompromised (incl. HIV)",
}
GROUP_NAMES = tuple(POPULATION_GROUPS)


class EvidenceStatus(str, Enum):
    EXCLUDED = "excluded"
    INCLUDED = "included"
    CONDITIONAL = "conditional"
    NOT_STATED = "not_stated"


class GroupEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: EvidenceStatus
    quote: str | None = None

    @model_validator(mode="after")
    def require_quote_for_evidence(self):
        if self.status != EvidenceStatus.NOT_STATED and not (self.quote or "").strip():
            raise ValueError(f"{self.status.value} status requires a supporting verbatim quote")
        if self.status == EvidenceStatus.NOT_STATED and self.quote:
            raise ValueError("not_stated status must not carry a quote")
        return self


class AgeRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    minimum_age: str | None = None
    maximum_age: str | None = None


class EligibilityExtraction(BaseModel):
    """Normalized extraction. Every evidence quote must be present in source text."""
    model_config = ConfigDict(extra="forbid")
    nct_id: str
    age_range: AgeRange
    sex: Literal["MALE", "FEMALE", "ALL", "UNKNOWN"]
    pregnancy: GroupEvidence
    breastfeeding: GroupEvidence
    kidney_impairment: GroupEvidence
    liver_impairment: GroupEvidence
    allergy: GroupEvidence
    cancer: GroupEvidence
    immunocompromised: GroupEvidence
    eligibility_criteria: str = Field(repr=False)
    source_hash: str

    @model_validator(mode="after")
    def quotes_must_be_verbatim(self):
        source = self.eligibility_criteria or ""
        for name in GROUP_NAMES:
            quote = getattr(self, name).quote
            if quote and quote not in source:
                raise ValueError(f"{name} quote is not an exact substring of eligibility_criteria")
        return self


class ApplicabilityDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["supported", "outside_range", "excluded", "not_stated"]
    refused: bool
    reason: str
    supporting_quote: str | None = None
    source_field: str | None = None
    source_texts: list[str] = Field(default_factory=list, exclude=True, repr=False)

    @model_validator(mode="after")
    def guard_return_path(self):
        if self.status == "not_stated" and (not self.refused or not self.reason.strip()):
            raise ValueError("not_stated decisions must refuse with a reason")
        if self.status != "not_stated" and self.refused:
            raise ValueError("a supported/outside_range/excluded result cannot be marked refused")
        if self.status != "not_stated" and not (self.supporting_quote or "").strip():
            raise ValueError("non-refusal decisions require a supporting registry quote")
        if self.supporting_quote and not any(self.supporting_quote in source for source in self.source_texts):
            raise ValueError("supporting quote is not present in the provided registry source text")
        return self


class UserProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: int | None = Field(default=None, ge=0, le=120)
    sex: Literal["MALE", "FEMALE", "OTHER", "UNKNOWN"] | None = None
    pregnancy: bool | None = None
    breastfeeding: bool | None = None
    kidney_impairment: bool | None = None
    liver_impairment: bool | None = None
    allergy: bool | None = None
    cancer: bool | None = None
    immunocompromised: bool | None = None
