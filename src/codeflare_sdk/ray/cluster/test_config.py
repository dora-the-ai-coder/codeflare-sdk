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

import os
from pathlib import Path

import pytest
import yaml

from codeflare_sdk.common.utils.unit_test_support import (
    apply_template,
    create_cluster_all_config_params,
    create_cluster_wrong_type,
    get_example_extended_storage_opts,
    get_template_variables,
)
from codeflare_sdk.ray.cluster.cluster import Cluster, ClusterConfiguration
from codeflare_sdk.ray.cluster.config import WorkerGroupSpec

parent = Path(__file__).resolve().parents[4]  # project directory
expected_clusters_dir = f"{parent}/tests/test_cluster_yamls"
cluster_dir = os.path.expanduser("~/.codeflare/resources/")


def test_default_cluster_creation(mocker):
    # Create a Ray Cluster using the default config variables
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(ClusterConfiguration(name="default-cluster", namespace="ns"))

    expected_rc = apply_template(
        f"{expected_clusters_dir}/ray/default-ray-cluster.yaml",
        get_template_variables(),
    )

    assert cluster.resource_yaml == expected_rc


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_config_creation_all_parameters(mocker):
    from codeflare_sdk.ray.cluster.config import DEFAULT_RESOURCE_MAPPING

    expected_extended_resource_mapping = DEFAULT_RESOURCE_MAPPING
    expected_extended_resource_mapping.update({"example.com/gpu": "GPU"})
    expected_extended_resource_mapping["intel.com/gpu"] = "TPU"
    volumes, volume_mounts = get_example_extended_storage_opts()

    cluster = create_cluster_all_config_params(mocker, "test-all-params")
    assert cluster.config.name == "test-all-params" and cluster.config.namespace == "ns"
    assert cluster.config.head_cpu_requests == 4
    assert cluster.config.head_cpu_limits == 8
    assert cluster.config.head_memory_requests == "12G"
    assert cluster.config.head_memory_limits == "16G"
    assert cluster.config.head_extended_resource_requests == {
        "nvidia.com/gpu": 1,
        "intel.com/gpu": 2,
    }
    assert cluster.config.worker_cpu_requests == 4
    assert cluster.config.worker_cpu_limits == 8
    assert cluster.config.num_workers == 10
    assert cluster.config.worker_memory_requests == "12G"
    assert cluster.config.worker_memory_limits == "16G"
    assert cluster.config.envs == {
        "key1": "value1",
        "key2": "value2",
        "RAY_USAGE_STATS_ENABLED": "0",
    }
    assert cluster.config.image == "example/ray:tag"
    assert cluster.config.image_pull_secrets == ["secret1", "secret2"]
    assert cluster.config.write_to_file is True
    assert cluster.config.verify_tls is True
    assert cluster.config.labels == {"key1": "value1", "key2": "value2"}
    assert cluster.config.worker_extended_resource_requests == {"nvidia.com/gpu": 1}
    assert (
        cluster.config.extended_resource_mapping == expected_extended_resource_mapping
    )
    assert cluster.config.overwrite_default_resource_mapping is True
    assert cluster.config.local_queue == "local-queue-default"
    assert cluster.config.annotations == {
        "app.kubernetes.io/managed-by": "test-prefix",
        "key1": "value1",
        "key2": "value2",
    }
    assert cluster.config.volumes == volumes
    assert cluster.config.volume_mounts == volume_mounts

    with open(f"{cluster_dir}test-all-params.yaml", "r") as f:
        actual = yaml.load(f, Loader=yaml.FullLoader)
    expected = apply_template(
        f"{expected_clusters_dir}/ray/unit-test-all-params.yaml",
        get_template_variables(),
    )
    assert actual == expected


def test_config_creation_wrong_type():
    with pytest.raises(TypeError) as error_info:
        create_cluster_wrong_type()

    assert len(str(error_info.value).splitlines()) == 4


def test_gcs_fault_tolerance_config_validation():
    config = ClusterConfiguration(
        name="test",
        namespace="ns",
        enable_gcs_ft=True,
        redis_address="redis:6379",
        redis_password_secret={"name": "redis-password-secret", "key": "password"},
        external_storage_namespace="new-ns",
    )

    assert config.enable_gcs_ft is True
    assert config.redis_address == "redis:6379"
    assert config.redis_password_secret == {
        "name": "redis-password-secret",
        "key": "password",
    }
    assert config.external_storage_namespace == "new-ns"

    try:
        ClusterConfiguration(name="test", namespace="ns", enable_gcs_ft=True)
    except ValueError as e:
        assert str(e) in "redis_address must be provided when enable_gcs_ft is True"

    try:
        ClusterConfiguration(
            name="test",
            namespace="ns",
            enable_gcs_ft=True,
            redis_address="redis:6379",
            redis_password_secret={"secret"},
        )
    except ValueError as e:
        assert (
            str(e)
            in "redis_password_secret must be a dictionary with 'name' and 'key' fields"
        )

    try:
        ClusterConfiguration(
            name="test",
            namespace="ns",
            enable_gcs_ft=True,
            redis_address="redis:6379",
            redis_password_secret={"wrong": "format"},
        )
    except ValueError as e:
        assert (
            str(e) in "redis_password_secret must contain both 'name' and 'key' fields"
        )


def test_ray_usage_stats_default(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(name="default-usage-stats-cluster", namespace="ns")
    )

    # Verify that usage stats are disabled by default
    assert cluster.config.envs["RAY_USAGE_STATS_ENABLED"] == "0"

    # Check that the environment variable is set in the YAML
    head_container = cluster.resource_yaml["spec"]["headGroupSpec"]["template"]["spec"][
        "containers"
    ][0]
    env_vars = {env["name"]: env["value"] for env in head_container["env"]}
    assert env_vars["RAY_USAGE_STATS_ENABLED"] == "0"


def test_ray_usage_stats_enabled(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="usage-stats-enabled-cluster",
            namespace="ns",
            enable_usage_stats=True,
        )
    )

    assert cluster.config.envs["RAY_USAGE_STATS_ENABLED"] == "1"

    head_container = cluster.resource_yaml["spec"]["headGroupSpec"]["template"]["spec"][
        "containers"
    ][0]
    env_vars = {env["name"]: env["value"] for env in head_container["env"]}
    assert env_vars["RAY_USAGE_STATS_ENABLED"] == "1"


def test_cluster_name_validation():
    with pytest.raises(ValueError):
        ClusterConfiguration(name="TestCluster", namespace="ns")
    with pytest.raises(ValueError):
        ClusterConfiguration(name="testcluster-", namespace="ns")
    with pytest.raises(ValueError):
        ClusterConfiguration(name="-testcluster", namespace="ns")


def test_autoscaling_config_valid():
    config = ClusterConfiguration(
        name="autoscale-test",
        namespace="ns",
        enable_autoscaling=True,
        min_workers=1,
        max_workers=8,
    )
    assert config.enable_autoscaling is True
    assert config.min_workers == 1
    assert config.max_workers == 8


def test_autoscaling_config_zero_min_workers():
    config = ClusterConfiguration(
        name="autoscale-zero-min",
        namespace="ns",
        enable_autoscaling=True,
        min_workers=0,
        max_workers=4,
    )
    assert config.min_workers == 0
    assert config.max_workers == 4


def test_autoscaling_config_missing_workers():
    with pytest.raises(
        ValueError, match="min_workers and max_workers must be provided"
    ):
        ClusterConfiguration(
            name="autoscale-missing",
            namespace="ns",
            enable_autoscaling=True,
        )


def test_autoscaling_config_missing_max_workers():
    with pytest.raises(
        ValueError, match="min_workers and max_workers must be provided"
    ):
        ClusterConfiguration(
            name="autoscale-missing-max",
            namespace="ns",
            enable_autoscaling=True,
            min_workers=1,
        )


def test_autoscaling_config_negative_min_workers():
    with pytest.raises(ValueError, match="min_workers must be >= 0"):
        ClusterConfiguration(
            name="autoscale-negative",
            namespace="ns",
            enable_autoscaling=True,
            min_workers=-1,
            max_workers=4,
        )


def test_autoscaling_config_max_less_than_min():
    with pytest.raises(ValueError, match="max_workers must be >= min_workers"):
        ClusterConfiguration(
            name="autoscale-bad-range",
            namespace="ns",
            enable_autoscaling=True,
            min_workers=5,
            max_workers=2,
        )


def test_autoscaling_disabled_ignores_workers():
    with pytest.warns(UserWarning, match="min_workers and max_workers are ignored"):
        config = ClusterConfiguration(
            name="no-autoscale",
            namespace="ns",
            enable_autoscaling=False,
            min_workers=1,
            max_workers=8,
        )
    assert config.enable_autoscaling is False


def test_autoscaling_spec_generation(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")
    mocker.patch(
        "codeflare_sdk.common.kueue.kueue.get_default_kueue_name",
        return_value=None,
    )

    cluster = Cluster(
        ClusterConfiguration(
            name="autoscale-cluster",
            namespace="ns",
            enable_autoscaling=True,
            min_workers=2,
            max_workers=10,
        )
    )

    spec = cluster.resource_yaml["spec"]
    assert spec["enableInTreeAutoscaling"] is True
    worker_group = spec["workerGroupSpecs"][0]
    assert worker_group["replicas"] == 2
    assert worker_group["minReplicas"] == 2
    assert worker_group["maxReplicas"] == 10


def test_autoscaling_blocked_when_local_queue_set(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    with pytest.raises(
        ValueError,
        match="Autoscaling is not supported when Kueue is enabled",
    ):
        Cluster(
            ClusterConfiguration(
                name="autoscale-kueue-explicit",
                namespace="ns",
                enable_autoscaling=True,
                min_workers=1,
                max_workers=8,
                local_queue="my-queue",
            )
        )


def test_autoscaling_blocked_when_default_queue_exists(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")
    mocker.patch(
        "codeflare_sdk.common.kueue.kueue.get_default_kueue_name",
        return_value="default-queue",
    )

    with pytest.raises(
        ValueError,
        match="Autoscaling is not supported when Kueue is enabled",
    ):
        Cluster(
            ClusterConfiguration(
                name="autoscale-kueue-default",
                namespace="ns",
                enable_autoscaling=True,
                min_workers=1,
                max_workers=8,
            )
        )


def test_autoscaling_allowed_when_no_queue(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")
    mocker.patch(
        "codeflare_sdk.common.kueue.kueue.get_default_kueue_name",
        return_value=None,
    )

    cluster = Cluster(
        ClusterConfiguration(
            name="autoscale-no-kueue",
            namespace="ns",
            enable_autoscaling=True,
            min_workers=1,
            max_workers=8,
        )
    )

    spec = cluster.resource_yaml["spec"]
    assert spec["enableInTreeAutoscaling"] is True


def test_autoscaling_disabled_spec_unchanged(mocker):
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(
        ClusterConfiguration(
            name="fixed-cluster",
            namespace="ns",
            num_workers=3,
        )
    )

    spec = cluster.resource_yaml["spec"]
    assert spec["enableInTreeAutoscaling"] is False
    worker_group = spec["workerGroupSpecs"][0]
    assert worker_group["replicas"] == 3
    assert worker_group["minReplicas"] == 3
    assert worker_group["maxReplicas"] == 3


def test_worker_group_spec_defaults():
    """Verify default values for WorkerGroupSpec."""
    spec = WorkerGroupSpec(name="test-group")
    assert spec.name == "test-group"
    assert spec.replicas == 1
    assert spec.min_replicas is None
    assert spec.max_replicas is None
    assert spec.cpu_requests == 1
    assert spec.cpu_limits == 1
    assert spec.memory_requests == "3G"
    assert spec.memory_limits == "6G"
    assert spec.extended_resource_requests == {}
    assert spec.tolerations is None
    assert spec.image == ""


def test_worker_group_spec_all_params():
    """Verify all parameters are accepted by WorkerGroupSpec."""
    from kubernetes.client import V1Toleration

    toleration = V1Toleration(
        key="nvidia.com/gpu", operator="Exists", effect="NoSchedule"
    )
    spec = WorkerGroupSpec(
        name="gpu-workers",
        replicas=4,
        min_replicas=2,
        max_replicas=8,
        cpu_requests=2,
        cpu_limits=4,
        memory_requests="8G",
        memory_limits="16G",
        extended_resource_requests={"nvidia.com/gpu": 1},
        tolerations=[toleration],
        image="example/ray:tag",
    )
    assert spec.name == "gpu-workers"
    assert spec.replicas == 4
    assert spec.min_replicas == 2
    assert spec.max_replicas == 8
    assert spec.cpu_requests == 2
    assert spec.cpu_limits == 4
    assert spec.memory_requests == "8G"
    assert spec.memory_limits == "16G"
    assert spec.extended_resource_requests == {"nvidia.com/gpu": 1}
    assert spec.tolerations == [toleration]
    assert spec.image == "example/ray:tag"


def test_worker_group_spec_invalid_name():
    """Verify RFC 1123 name validation."""
    with pytest.raises(ValueError):
        WorkerGroupSpec(name="InvalidName")
    with pytest.raises(ValueError):
        WorkerGroupSpec(name="test-group-")
    with pytest.raises(ValueError):
        WorkerGroupSpec(name="-test-group")


def test_worker_group_spec_negative_replicas():
    """Verify replicas must be >= 0."""
    with pytest.raises(ValueError, match="replicas must be >= 0 in worker group"):
        WorkerGroupSpec(name="test-group", replicas=-1)


def test_worker_group_spec_min_max_both_required():
    """Verify both min_replicas and max_replicas must be set together."""
    with pytest.raises(
        ValueError, match="min_replicas and max_replicas must both be set in worker group"
    ):
        WorkerGroupSpec(name="test-group", min_replicas=1)
    with pytest.raises(
        ValueError, match="min_replicas and max_replicas must both be set in worker group"
    ):
        WorkerGroupSpec(name="test-group", max_replicas=5)


def test_worker_group_spec_max_less_than_min():
    """Verify max_replicas must be >= min_replicas."""
    with pytest.raises(ValueError, match="max_replicas must be >= min_replicas in worker group"):
        WorkerGroupSpec(name="test-group", min_replicas=5, max_replicas=2)


def test_worker_group_spec_memory_normalization():
    """Verify integer memory values are converted to 'nG' strings."""
    spec = WorkerGroupSpec(name="test-group", memory_requests=8, memory_limits=16)
    assert spec.memory_requests == "8G"
    assert spec.memory_limits == "16G"


def test_worker_group_spec_memory_string_normalization():
    """Verify bare decimal string memory values get 'G' suffix added."""
    spec = WorkerGroupSpec(name="test-group", memory_requests="2", memory_limits="4")
    assert spec.memory_requests == "2G"
    assert spec.memory_limits == "4G"

    # Already-suffixed strings should not be modified
    spec2 = WorkerGroupSpec(
        name="test-group2", memory_requests="2Gi", memory_limits="4Gi"
    )
    assert spec2.memory_requests == "2Gi"
    assert spec2.memory_limits == "4Gi"


def test_worker_group_spec_type_validation():
    """Verify TypeError is raised for wrong field types."""
    with pytest.raises(TypeError, match="replicas.*should be of type.*in worker group"):
        WorkerGroupSpec(name="test-group", replicas="not-an-int")
    with pytest.raises(TypeError, match="cpu_requests.*should be of type.*in worker group"):
        WorkerGroupSpec(name="test-group", cpu_requests=[1, 2])


def test_worker_groups_valid():
    """Verify ClusterConfiguration accepts valid worker_groups."""
    config = ClusterConfiguration(
        name="multi-group-cluster",
        namespace="ns",
        worker_groups=[
            WorkerGroupSpec(name="cpu-workers", replicas=2),
            WorkerGroupSpec(
                name="gpu-workers",
                replicas=1,
                extended_resource_requests={"nvidia.com/gpu": 1},
            ),
        ],
    )
    assert len(config.worker_groups) == 2
    assert config.worker_groups[0].name == "cpu-workers"
    assert config.worker_groups[1].name == "gpu-workers"


def test_worker_groups_none_backward_compatible(mocker):
    """Verify None default doesn't change existing behavior."""
    mocker.patch("kubernetes.client.ApisApi.get_api_versions")
    mocker.patch("kubernetes.client.CustomObjectsApi.list_namespaced_custom_object")

    cluster = Cluster(ClusterConfiguration(name="legacy-cluster", namespace="ns"))
    assert cluster.config.worker_groups is None
    spec = cluster.resource_yaml["spec"]
    assert len(spec["workerGroupSpecs"]) == 1


def test_worker_groups_and_legacy_mutual_exclusivity():
    """Verify ValueError when both worker_groups and legacy params are used."""
    with pytest.raises(ValueError, match="Cannot use 'worker_groups' together with"):
        ClusterConfiguration(
            name="conflict-cluster",
            namespace="ns",
            num_workers=3,
            worker_groups=[WorkerGroupSpec(name="group1")],
        )


def test_worker_groups_with_modified_legacy_params():
    """Test each legacy param individually triggers mutual exclusivity."""
    for param, value in [
        ("worker_cpu_requests", 4),
        ("worker_cpu_limits", 4),
        ("worker_memory_requests", 8),
        ("worker_memory_limits", 16),
        ("worker_extended_resource_requests", {"nvidia.com/gpu": 1}),
    ]:
        with pytest.raises(ValueError, match="Cannot use 'worker_groups' together"):
            ClusterConfiguration(
                name="conflict-cluster",
                namespace="ns",
                worker_groups=[WorkerGroupSpec(name="group1")],
                **{param: value},
            )


def test_worker_groups_empty_list():
    """Verify ValueError for empty worker_groups list."""
    with pytest.raises(ValueError, match="worker_groups must not be empty"):
        ClusterConfiguration(
            name="empty-groups",
            namespace="ns",
            worker_groups=[],
        )


def test_worker_groups_duplicate_names():
    """Verify ValueError for duplicate group names."""
    with pytest.raises(ValueError, match="duplicate names"):
        ClusterConfiguration(
            name="dupe-groups",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(name="same-name"),
                WorkerGroupSpec(name="same-name"),
            ],
        )


def test_worker_groups_invalid_extended_resources():
    """Verify extended resource validation applies per-group."""
    with pytest.raises(
        ValueError, match="extended resource.*not found.*in worker group"
    ):
        ClusterConfiguration(
            name="bad-resource",
            namespace="ns",
            worker_groups=[
                WorkerGroupSpec(
                    name="bad-group",
                    extended_resource_requests={"nonexistent.io/device": 1},
                ),
            ],
        )


def test_worker_groups_with_autoscaling_mutual_exclusivity():
    """Verify ValueError when worker_groups and autoscaling params are used together."""
    with pytest.raises(ValueError, match="Cannot use 'worker_groups' together"):
        ClusterConfiguration(
            name="autoscale-conflict",
            namespace="ns",
            worker_groups=[WorkerGroupSpec(name="g", replicas=1)],
            enable_autoscaling=True,
            min_workers=1,
            max_workers=5,
        )


def test_worker_groups_with_tolerations_mutual_exclusivity():
    """Verify ValueError when worker_groups and worker_tolerations are used together."""
    from kubernetes.client import V1Toleration

    with pytest.raises(ValueError, match="worker_tolerations"):
        ClusterConfiguration(
            name="tol-conflict",
            namespace="ns",
            worker_groups=[WorkerGroupSpec(name="g", replicas=1)],
            worker_tolerations=[V1Toleration(key="key")],
        )


def test_worker_group_spec_negative_min_replicas():
    """Verify min_replicas must be >= 0."""
    with pytest.raises(ValueError, match="min_replicas must be >= 0 in worker group"):
        WorkerGroupSpec(name="g", replicas=2, min_replicas=-1, max_replicas=5)


def test_worker_group_spec_replicas_zero():
    group = WorkerGroupSpec(name="zero-replicas", replicas=0)
    assert group.replicas == 0


# Make sure to always keep this function last
def test_cleanup():
    os.remove(f"{cluster_dir}test-all-params.yaml")
