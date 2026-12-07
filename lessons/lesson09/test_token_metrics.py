from generation_metrics import token_metrics

ground_truth = "Employees can work remotely"

predictions = [
    "Employees can work remotely",

    "Employees can work remotely today",

    "Employees can work",

    "Employees cannot work remotely",

    "Employees receive annual leave",

    "Employees can work work remotely"
]

for prediction in predictions:

    precision, recall, f1 = token_metrics(
        prediction,
        ground_truth
    )

    print("\nPrediction:", prediction)

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("F1:", round(f1, 4))