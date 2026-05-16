import kfp
from kfp import dsl
from kubernetes.client.models import V1EnvVar, V1EnvVarSource, V1SecretKeySelector

def data_processing_op():
    return dsl.ContainerOp(
        name='Data Processing',
        image='tannushreevaishnav/colorectral-cancer-prediction-app:latest',
        command=['python', 'src/data_processing.py'],
    ).add_pvolumes({
        '/app/artifacts/processed': dsl.PipelineVolume(pvc='pipeline-artifacts-pvc')
    })

def model_training_op():
    op = dsl.ContainerOp(
        name='Model Training',
        image='tannushreevaishnav/colorectral-cancer-prediction-app:latest',
        command=['python', 'src/model_training.py'],
    ).add_pvolumes({
        '/app/artifacts/processed': dsl.PipelineVolume(pvc='pipeline-artifacts-pvc')
    })
    op.add_env_variable(V1EnvVar(
        name='DAGSHUB_TOKEN',
        value_from=V1EnvVarSource(
            secret_key_ref=V1SecretKeySelector(
                name='dagshub-secret',
                key='DAGSHUB_TOKEN'
            )
        )
    ))
    return op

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