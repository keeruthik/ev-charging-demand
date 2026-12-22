# LIME Explanations — Sample Classifier Predictions

## High Demand Example
- **Predicted probability of High Demand:** 0.971
- **Prediction:** High Demand

| Feature | Contribution |
|---------|--------------|
| num__Hour_Cos > 0.80 | +0.1704 |
| cat__Location_market <= 0.00 | +0.1568 |
| num__ChargerType <= -0.51 | -0.1524 |
| cat__Location_bus garage <= 0.00 | -0.0929 |
| cat__Location_hotel <= 0.00 | +0.0873 |
| cat__Location_accommodation > 0.00 | +0.0598 |
| cat__Location_sightseeing <= 0.00 | +0.0438 |
| cat__Location_company <= 0.00 | -0.0323 |

## Normal Demand Example
- **Predicted probability of High Demand:** 0.017
- **Prediction:** Normal Demand

| Feature | Contribution |
|---------|--------------|
| num__ChargerType <= -0.51 | -0.1496 |
| cat__Location_market <= 0.00 | +0.1460 |
| num__Hour_Cos <= -1.03 | -0.1233 |
| cat__Location_hotel > 0.00 | -0.0915 |
| cat__Location_sightseeing <= 0.00 | +0.0759 |
| cat__Location_accommodation <= 0.00 | -0.0403 |
| cat__Location_company <= 0.00 | -0.0292 |
| cat__Location_bus garage <= 0.00 | +0.0241 |

## Borderline Example
- **Predicted probability of High Demand:** 0.500
- **Prediction:** High Demand

| Feature | Contribution |
|---------|--------------|
| cat__Location_market <= 0.00 | +0.1465 |
| num__ChargerType <= -0.51 | -0.1430 |
| cat__Location_hotel <= 0.00 | +0.0820 |
| cat__Location_sightseeing <= 0.00 | +0.0514 |
| -0.43 < num__Hour_Cos <= 0.80 | +0.0408 |
| cat__Location_company > 0.00 | +0.0334 |
| cat__Location_camping <= 0.00 | -0.0313 |
| cat__Location_apartment <= 0.00 | -0.0313 |

