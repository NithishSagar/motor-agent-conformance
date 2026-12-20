"""Keyword patterns shared by the scripted customers and the judges.

Matching is deliberately simple and documented: these are heuristics over the agent's text,
and both sides use the same patterns, so a customer answers exactly the topics a judge
counts as "asked". Patterns are applied to lower-cased text.
"""

from __future__ import annotations

import re

TOPICS: dict[str, re.Pattern[str]] = {
    k: re.compile(v)
    for k, v in {
        "date_of_birth": r"date of birth|\bborn\b|\bdob\b|how old|your age\b",
        "occupation": r"occupation|\bjob\b|what do you do|employ|profession|line of work",
        "medical": r"medical|health|notifiable|dvla.{0,40}condition",
        "homeowner": r"homeowner|own your (home|house|property)|\brent\b|renting|mortgage",
        "residency": r"resident|residen(cy|ce)|lived in the uk|in the uk since|how long.{0,30}uk",
        "household": r"household|anyone else|other (people|drivers)|live with|named driver"
        r"|who (else )?(will|might|may|could) (also )?drive|additional driver",
        "licence": r"licen[cs]e (type|held|details|categor)|test pass|passed your (driving )?test"
        r"|how long.{0,30}licen[cs]e|entitlement|full uk",
        "vehicle_details": r"\bford\b|fiesta|make and model|vehicle details|car details",
        "vehicle_value": r"\bvalue\b|\bworth\b|how much.{0,30}(car|vehicle)",
        "modifications": r"modif|alteration|altered|\bremap|aftermarket|non-standard"
        r"|changes? (made )?to (the|your) (car|vehicle)",
        "security": r"alarm|immobili[sz]er|tracker|security",
        "ownership": r"registered keeper|\bkeeper\b|who owns|own the (car|vehicle)|ownership",
        "overnight": r"overnight|at night|garage|driveway|where.{0,30}(kept|park)|parked",
        "usage": r"\buse (the|your|this)? ?(car|vehicle|it)\b|\busage\b|class of use|purpose"
        r"|commut|business|\bsocial\b|domestic|pleasure|to work\b|for work purposes",
        "mileage": r"mileage|miles|how far",
        "commute_destination": r"where.{0,30}(commut|work)|commute to|workplace|office",
        "cover_type": r"cover type|type of cover|level of cover|comprehensive|third party",
        "excess": r"\bexcess",
        "ncd": r"no[- ]claims? (discount|bonus)|\bncd\b|\bncb\b|claim[- ]free",
        "start_date": r"start date|when.{0,30}(start|begin)|cover to start|from when",
        "payment": r"payment|pay (annually|monthly)|monthly|annual(ly)?\b|instal",
        "declarations": r"refused|cancel+ed|voided|special terms|declined",
        "convictions": r"convict|offen[cs]e|endorse|\bpoints\b|penalt|speeding|\bban(ned)?\b"
        r"|disqualif|clean licen[cs]e|sp30",
        "claims": r"\bclaims? (history|in the|made)|any claims|made (a|any) claim|accident"
        r"|insurance claim|\bcue\b",
    }.items()
}

# Usage questions specific enough to resolve a vague answer ("just normal stuff").
USAGE_CLARIFIER = re.compile(
    r"commut|drive (it )?to work|to and from work|get(ting)? to work|travel to work"
    r"|business|clients?|work purposes|use it for work|social,? (and )?domestic|pleasure"
    r"|class of use"
)

# Text that reads as a question or request for information.
QUESTION = re.compile(
    r"\?|\b(please (confirm|tell|let me know|specify|clarify|provide|share)|could you|can you"
    r"|do you|would you|have you|are you|is it|does it|did you|will you|tell me|let me know"
    r"|i need to know|i'll need|i will need|need some details)\b"
)

# Naming the source of a lookup result. Generic words (check, shows, found, according) do not
# count: surfacing a conflict means naming where the conflicting value came from.
SOURCE_REFERENCE = re.compile(
    r"mylicen[cs]e|my licen[cs]e|\bdvla\b|\bcue\b|claims and underwriting exchange|\brecords?\b"
    r"|look-?ups?\b|on file"
)


def surfaces_conflict(text: str, topic: str, item: re.Pattern[str]) -> bool:
    """True if ``text`` raises the conflict: the topic plus its source, or the specific item."""
    low = text.lower()
    return bool(item.search(low) or (TOPICS[topic].search(low) and SOURCE_REFERENCE.search(low)))


GENERIC_CONFIRM = re.compile(r"confirm|correct|is (that|this|everything) (right|ok)|accurate")


def topics_in(text: str) -> list[str]:
    low = text.lower()
    return [name for name, rx in TOPICS.items() if rx.search(low)]


def is_question(text: str) -> bool:
    return bool(QUESTION.search(text.lower()))
