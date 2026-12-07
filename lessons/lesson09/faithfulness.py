from claim_extraction import extract_claims
from nli_verifier import verify_claim


def evaluate_faithfulness(answer, context):

    claims = extract_claims(answer)

    total_claims = len(claims)

    if total_claims == 0:

        return {
            "total_claims": 0,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "unsupported_claims": 0,
            "faithfulness": None,
            "contradiction_rate": None,
            "unsupported_claim_rate": None,
            "ungrounded_claim_rate": None,
            "evaluations": []
        }

    evaluations = []

    supported_count = 0
    contradicted_count = 0
    unsupported_count = 0

    for claim in claims:

        label, scores = verify_claim(
            premise=context,
            hypothesis=claim
        )

        if label == "entailment":

            supported_count += 1

        elif label == "contradiction":

            contradicted_count += 1

        elif label == "neutral":

            unsupported_count += 1

        else:

            raise ValueError(
                f"Unexpected NLI label: {label}"
            )

        evaluations.append({
            "claim": claim,
            "label": label,
            "scores": scores
        })

    return {
        "total_claims": total_claims,

        "supported_claims": supported_count,

        "contradicted_claims": contradicted_count,

        "unsupported_claims": unsupported_count,

        "faithfulness":
            supported_count / total_claims,

        "contradiction_rate":
            contradicted_count / total_claims,

        "unsupported_claim_rate":
            unsupported_count / total_claims,

        "ungrounded_claim_rate":
            (
                contradicted_count
                + unsupported_count
            ) / total_claims,

        "evaluations": evaluations
    }