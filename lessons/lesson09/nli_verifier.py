import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# Load the NLI model

model_name = "cross-encoder/nli-deberta-v3-small"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name
)

model = model.to("cpu")

model.eval()


# Verify a claim against a premise

def verify_claim(premise, hypothesis):

    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = model(**inputs)

    logits = outputs.logits

    probabilities = torch.softmax(
        logits,
        dim=-1
    )[0]

    if not torch.isfinite(probabilities).all():

        raise ValueError(
            "NLI model returned invalid probabilities"
        )

    scores = {
        model.config.id2label[index].lower():
            float(probability)
        for index, probability in enumerate(
            probabilities
        )
    }

    predicted_label = max(
        scores,
        key=scores.get
    )

    return predicted_label, scores


# Display model information

if __name__ == "__main__":

    print("Model:", model_name)

    print("Number of labels:", model.config.num_labels)

    print("Label mapping:", model.config.id2label)

    print(
        "Number of parameters:",
        sum(p.numel() for p in model.parameters())
    )