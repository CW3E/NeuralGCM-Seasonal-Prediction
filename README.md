# NeuralGCM seasonal prediction  
This repository contains the scripts that generate the NeuralGCM-based seasonal forecasts presented in the manuscript titled "Ocean boundary forecasts enhance hybrid dynamical–AI seasonal prediction". Provided code covers boundary condition creation, NeuralGCM model running, forecast processing, and evalution. The following are the specific contents of each folder:

- `ocean_boundary_conditions/`: SEAS5 anomalies + ERA5 climatology SST/sea-ice forcing, persisted anomalies + ERA5 climatology SST/sea-ice forcing.
- `forecast/`:  run NeuralGCM to generate seasonal forecasts.
- `processing/climatology/`: NeuralGCM, SEAS5 and reference ERA5 climatologies.
- `processing/anomalies/`: seasonal and monthly model anomalies and ERA5 reference anomalies.
- `evaluation/`: TCC, RMSE, precipitation RPSS, ensemble spread/error, and reliability.
- `evaluation/significance/`: paired temporal/bootstrap skill differences, RPSS differences, confidence intervals, bootstrap p-values.
- `utils/`: required shared modules, unit/calendar handling.
