# Copyright 2024 IBM, Red Hat
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections import namedtuple
import sys
from .build_ray_cluster import (
    gen_names,
    update_image,
    build_ray_cluster,
    _cpu_limit_to_num_cpus,
)
import uuid
from codeflare_sdk.ray.cluster.cluster import ClusterConfiguration, Cluster
from codeflare_sdk.ray.cluster.config import WorkerGroupSpec
from kubernetes.client import V1Toleration


def test_gen_names_with_name(mocker):
    mocker.patch.object(
        uuid, "uuid4", return_value=uuid.UUID("00000000-0000-0000-0000-000000000001")
    )
    name = "myname"
    cluster_name = gen_names(name)
    assert cluster_name == name


def test_gen_names_without_name(mocker):
    mocker.patch.object(
        uuid, "uuid4", return_value=uuid.UUID("00000000-0000-0000-0000-000000000001")
    )
    cluster_name = gen_names(None)
    assert cluster_name.startswith("cluster-")


def test_update_image_without_supported_python_version(mocker):
    # Mock SUPPORTED_PYTHON_VERSIONS
    mocker.patch.dict(
        "codeflare_sdk.common.utils.constants.SUPPORTED_PYTHON_VERSIONS",
        {
            "3.11": "ray-py3.11",
            "3.12": "ray-py3.12",
        },
    )

    # Create a namedtuple to mock sys.version_info
    VersionInfo = namedtuple(
        "version_info", ["major", "minor", "micro", "releaselevel", "serial"]
    )
    mocker.patch.object(sys, "version_info", VersionInfo(3, 8, 0, "final", 0))

    # Mock warnings.warn to check if it gets called
    warn_mock = mocker.patch("warnings.warn")

    # Call the update_image function with no image provided
    image = update_image(None)

    # Assert that the warning was called with the expected message
    warn_mock.assert_called_once_with(
        "No default Ray image defined for 3.8. Please provide your own image or use one of the following python versions: 3.11, 3.12."
    )

    # Assert that no image was set since the Python version is not supported
    assert image is None


def test_cpu_limit_to_num_cpus():
    assert _cpu_limit_to_num_cpus(2) == "2"
    assert _cpu_limit_to_num_cpus(0) == "0"
    assert _cpu_limit_to_num_cpus(1) == "1"
    assert _cpu_limit_to_num_cpus("500m") == "1"
    assert _cpu_limit_to_num_cpus("1000m") == "1"
    assert _cpu_limit_to_num_cpus("2000m") == "2"
    assert _cpu_limit_to_num_cpus("250m") == "1"
    assert _cpu_limit_to_num_cpus("1") == "1"
    assert _cpu_limit_to_num_cpus("4") == "4"
    assert _cpu_limit_to_num_cpus("8") == "8"


def test_build_ray_cluster_with_gcs_ft(mocker):
    mocker.patch("kubernetes.config.load_kube_config", return_value="ignore")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="test",
            namespace="ns",
            enable_gcs_ft=True,
            redis_address="redis:6379",
            redis_password_secret={"name": "redis-password-secret", "key": "password"},
            external_storage_namespace="new-ns",
        )
    )

    mocker.patch("codeflare_sdk.ray.cluster.build_ray_cluster.config_check")
    mocker.patch(
        "codeflare_sdk.ray.cluster.build_ray_cluster.get_api_client", return_value=None
    )
    mocker.patch(
        "codeflare_sdk.ray.cluster.build_ray_cluster.update_image", return_value=None
    )

    resource = build_ray_cluster(cluster)

    assert "spec" in resource
    assert "gcsFaultToleranceOptions" in resource["spec"]

    gcs_ft_options = resource["spec"]["gcsFaultToleranceOptions"]

    assert gcs_ft_options["redisAddress"] == "redis:6379"
    assert gcs_ft_options["externalStorageNamespace"] == "new-ns"
    assert (
        gcs_ft_options["redisPassword"]["valueFrom"]["secretKeyRef"]["name"]
        == "redis-password-secret"
    )
    assert (
        gcs_ft_options["redisPassword"]["valueFrom"]["secretKeyRef"]["key"]
        == "password"
    )


def test_multi_worker_group_yaml_generation(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="multi-group-test",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(name="cpu-workers", replicas=2, cpu_requests=2, cpu_limits=4),
                WorkerGroupSpec(
                    name="gpu-workers",
                    replicas=1,
                    cpu_requests=4,
                    cpu_limits=8,
                    memory_requests=16,
                    memory_limits=32,
                    extended_resource_requests={"nvidia.com/gpu": 2},
                ),
            ],
        )
    )

    spec = cluster.resource_yaml["spec"]
    worker_groups = spec["workerGroupSpecs"]
    assert len(worker_groups) == 2

    cpu_group = worker_groups[0]
    assert cpu_group["groupName"] == "cpu-workers"
    assert cpu_group["replicas"] == 2
    assert cpu_group["rayStartParams"]["num-gpus"] == "0"

    gpu_group = worker_groups[1]
    assert gpu_group["groupName"] == "gpu-workers"
    assert gpu_group["replicas"] == 1
    assert gpu_group["rayStartParams"]["num-gpus"] == "2"

    # Verify container CPU/memory resources for both worker groups
    cpu_container = cpu_group["template"]["spec"]["containers"][0]
    assert cpu_container["resources"]["requests"]["cpu"] == 2
    assert cpu_container["resources"]["limits"]["cpu"] == 4
    assert cpu_container["resources"]["requests"]["memory"] == "3G"
    assert cpu_container["resources"]["limits"]["memory"] == "6G"

    gpu_container = gpu_group["template"]["spec"]["containers"][0]
    assert gpu_container["resources"]["requests"]["cpu"] == 4
    assert gpu_container["resources"]["limits"]["cpu"] == 8
    assert gpu_container["resources"]["requests"]["memory"] == "16G"
    assert gpu_container["resources"]["limits"]["memory"] == "32G"


def test_multi_worker_group_per_group_image(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="image-test",
            namespace="ns",
            image="default/ray:latest",
            worker_groups=[
                WorkerGroupSpec(name="default-image", replicas=1),
                WorkerGroupSpec(name="custom-image", replicas=1, image="custom/ray:v2"),
            ],
        )
    )

    spec = cluster.resource_yaml["spec"]
    groups = spec["workerGroupSpecs"]

    default_container = groups[0]["template"]["spec"]["containers"][0]
    custom_container = groups[1]["template"]["spec"]["containers"][0]
    assert default_container["image"] == "default/ray:latest"
    assert custom_container["image"] == "custom/ray:v2"


def test_single_worker_group_unchanged(mocker):
    """Verify legacy path produces identical output when worker_groups=None."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(name="legacy-test", namespace="ns", num_workers=3)
    )

    spec = cluster.resource_yaml["spec"]
    worker_groups = spec["workerGroupSpecs"]
    assert len(worker_groups) == 1
    assert worker_groups[0]["groupName"] == "small-group-legacy-test"
    assert worker_groups[0]["replicas"] == 3


def test_multi_worker_group_gpu_extended_resources(mocker):
    """Verify GPU resources are correctly computed and JSON-escaped per group."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="gpu-resource-test",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(name="cpu-only", replicas=2),
                WorkerGroupSpec(
                    name="gpu-group",
                    replicas=1,
                    extended_resource_requests={"nvidia.com/gpu": 4},
                ),
            ],
        )
    )

    spec = cluster.resource_yaml["spec"]
    groups = spec["workerGroupSpecs"]

    cpu_group = groups[0]
    assert cpu_group["rayStartParams"]["num-gpus"] == "0"
    assert cpu_group["rayStartParams"]["resources"] == '"{}"'

    gpu_group = groups[1]
    assert gpu_group["rayStartParams"]["num-gpus"] == "4"

    gpu_container = gpu_group["template"]["spec"]["containers"][0]
    assert gpu_container["resources"]["limits"]["nvidia.com/gpu"] == 4
    assert gpu_container["resources"]["requests"]["nvidia.com/gpu"] == 4


def test_multi_worker_group_min_max_replicas(mocker):
    """Verify per-group min/max replicas are set in YAML."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="autoscale-groups",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(
                    name="scaling-group",
                    replicas=2,
                    min_replicas=1,
                    max_replicas=10,
                ),
            ],
        )
    )

    spec = cluster.resource_yaml["spec"]
    group = spec["workerGroupSpecs"][0]
    assert group["replicas"] == 2
    assert group["minReplicas"] == 1
    assert group["maxReplicas"] == 10


def test_multi_worker_group_defaults_min_max_to_replicas(mocker):
    """Verify that when min/max not set, they default to replicas."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="fixed-groups",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(name="fixed-group", replicas=5),
            ],
        )
    )

    spec = cluster.resource_yaml["spec"]
    group = spec["workerGroupSpecs"][0]
    assert group["replicas"] == 5
    assert group["minReplicas"] == 5
    assert group["maxReplicas"] == 5


def test_multi_worker_group_container_spec(mocker):
    """Verify container name, lifecycle, and image_pull_policy per group."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="container-spec-test",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(name="test-group", replicas=1),
            ],
        )
    )

    spec = cluster.resource_yaml["spec"]
    container = spec["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    assert container["name"] == "machine-learning"
    assert container["imagePullPolicy"] == "Always"
    assert "lifecycle" in container
    assert "preStop" in container["lifecycle"]


def test_cluster_down_with_multi_worker_groups(mocker):
    """Verify cluster.down() works with multi-worker-group clusters."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="teardown-test",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(name="group-a", replicas=1),
                WorkerGroupSpec(name="group-b", replicas=2),
            ],
        )
    )

    mock_delete = mocker.patch(
        "kubernetes.client.CustomObjectsApi.delete_namespaced_custom_object"
    )
    mocker.patch("kubernetes.config.load_kube_config")

    cluster.down()

    mock_delete.assert_called_once()
    call_kwargs = mock_delete.call_args
    assert call_kwargs.kwargs["name"] == "teardown-test"


def test_backward_compatibility_default_cluster(mocker):
    """Regression test: default cluster output is identical pre/post change."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(ClusterConfiguration(name="compat-test", namespace="ns"))

    spec = cluster.resource_yaml["spec"]
    assert spec["enableInTreeAutoscaling"] is False
    assert len(spec["workerGroupSpecs"]) == 1

    wg = spec["workerGroupSpecs"][0]
    assert wg["groupName"] == "small-group-compat-test"
    assert wg["replicas"] == 1
    assert wg["minReplicas"] == 1
    assert wg["maxReplicas"] == 1

    container = wg["template"]["spec"]["containers"][0]
    assert container["name"] == "machine-learning"
    assert container["resources"]["requests"]["cpu"] == 1
    assert container["resources"]["limits"]["cpu"] == 1


def test_multi_worker_group_tolerations(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.config.load_kube_config", return_value="ignore")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    tolerations = [
        V1Toleration(
            key="gpu-node",
            operator="Equal",
            value="true",
            effect="NoSchedule",
        )
    ]

    config = ClusterConfiguration(
        name="toleration-test",
        namespace="ns",
        worker_groups=[
            WorkerGroupSpec(
                name="gpu-workers",
                replicas=2,
                tolerations=tolerations,
            ),
        ],
    )
    cluster = Cluster(config)

    rc = build_ray_cluster(cluster)
    worker_spec = rc["spec"]["workerGroupSpecs"][0]
    pod_spec = worker_spec["template"]["spec"]

    # Verify tolerations are present in pod spec
    assert pod_spec["tolerations"] is not None
    found_toleration = False
    for t in pod_spec["tolerations"]:
        if (
            t["key"] == "gpu-node"
            and t["operator"] == "Equal"
            and t["value"] == "true"
            and t["effect"] == "NoSchedule"
        ):
            found_toleration = True
            break
    assert found_toleration, "Per-group toleration not found in generated YAML"
