import kfp
from kfp import dsl

def data_processing_op():
    return dsl.ContainerOp(
        name='Data Processing',
        image='tannushreevaishnav/colorectral-cancer-prediction-app:latest',
        command=['python', 'src/data_processing.py'],
    ).add_pvolumes({'/app/artifacts': dsl.PipelineVolume(pvc='pipeline-artifacts-pvc')})

def model_training_op():
    return dsl.ContainerOp(
        name='Model Training',
        image='tannushreevaishnav/colorectral-cancer-prediction-app:latest',
        command=['python', 'src/model_training.py'],
    ).add_pvolumes({'/app/artifacts': dsl.PipelineVolume(pvc='pipeline-artifacts-pvc')})

@dsl.pipeline(
    name='Colorectal Cancer Prediction Pipeline',
    description='A kubeflow pipeline for data processing and model training for colorectal cancer prediction.'
)
def mlops_pipeline():
    data_processing = data_processing_op()
    model_training = model_training_op().after(data_processing)

if __name__ == '__main__':
    kfp.compiler.Compiler().compile(
        mlops_pipeline, 'colorectal_cancer_pipeline.yaml'
    )