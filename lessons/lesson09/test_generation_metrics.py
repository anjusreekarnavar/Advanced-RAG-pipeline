from generation_metrics import exact_match

ground_truth = (
    "Employees can work remotely up to three days "
    "per week with manager approval."
)

predictions = [
    "Employees can work remotely up to three days per week with manager approval.",

    "Employees can work remotely up to three days per week with manager approval [1].",

    "Based on the information provided, employees can work remotely up to three days per week with manager approval.",

    "Employees can work remotely up to five days per week with manager approval."
]

for prediction in predictions:

    score = exact_match(
        prediction,
        ground_truth
    )

    print("\nPrediction:", prediction)
    print("Exact Match:", score)