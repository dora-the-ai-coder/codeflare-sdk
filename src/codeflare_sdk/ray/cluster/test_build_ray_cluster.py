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


def test_multi_worker_group_env_merge(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="env-merge-test",
            namespace="ns",
            envs={"SHARED": "cluster-val", "CLUSTER_ONLY": "yes"},
            worker_groups=[
                WorkerGroupSpec(
                    name="env-group",
                    replicas=1,
                    envs={"SHARED": "group-override", "GROUP_ONLY": "yes"},
                ),
            ],
        )
    )

    spec = cluster.resource_yaml["spec"]
    container = spec["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    env_dict = {e["name"]: e["value"] for e in container["env"]}
    assert env_dict["SHARED"] == "group-override"
    assert env_dict["CLUSTER_ONLY"] == "yes"
    assert env_dict["GROUP_ONLY"] == "yes"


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
