# Azure Machine Learning Python SDK Notebooks

### Important Notice

With the introduction of Azure Machine Learning SDK v2, this repository containing samples for SDK v1 has been deprecated and is no longer actively maintained.

Users are encouraged to explore the [Azure Machine Learning SDK v2 samples repository](https://github.com/Azure/azureml-examples) for the latest examples and guidance on building, training, and deploying machine learning models using the updated SDK.

Welcome to the Azure Machine Learning Python SDK Notebooks repository! This repository provides sample notebooks to help developers and data scientists explore Azure Machine Learning capabilities.

## Getting Started

These notebooks are recommended for use in an Azure Machine Learning [Compute Instance](https://learn.microsoft.com/azure/machine-learning/concept-compute-instance), where most of the required environment setup is already available.

However, you can also run these notebooks in your local development environment or other supported environments by installing the required Azure ML packages.

### Install the Core Package

```bash
pip install azureml-core
```

### Install Additional Packages

Depending on the notebook or functionality you want to use, install the required packages:

```bash
pip install azureml-mlflow
pip install azureml-dataset-runtime
pip install azureml-automl-runtime
pip install azureml-pipeline
pip install azureml-pipeline-steps
```

Install additional dependencies as needed.

We recommend starting with the available [Quickstart Tutorials](tutorials/compute-instance-quickstarts) to understand the basics of Azure Machine Learning.

## Contributing

This repository is a push-only mirror. Pull requests submitted to this repository are not accepted or monitored.

## Code of Conduct

This project follows the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).

Please review the [Code of Conduct](CODE_OF_CONDUCT.md) for more information.

## References

- [Azure Machine Learning Documentation](https://learn.microsoft.com/azure/machine-learning/)
- [Azure Machine Learning SDK v2 Examples](https://github.com/Azure/azureml-examples)
- [Azure Machine Learning Python SDK Documentation](https://learn.microsoft.com/python/api/overview/azure/ml/)

