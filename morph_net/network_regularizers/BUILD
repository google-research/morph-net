load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")
load("//third_party/bazel_rules/rules_python/python:py_test.bzl", "py_test")

package(
    default_applicable_licenses = ["//third_party/py/morph_net:license"],
    default_visibility = ["//visibility:public"],
)

licenses(["notice"])

py_library(
    name = "activation_regularizer",
    srcs = ["activation_regularizer.py"],
    strict_deps = False,
    type_checking = True,
    deps = [
        ":cost_calculator",
        ":resource_function",
        "//third_party/py/morph_net/framework:batch_norm_source_op_handler",
        "//third_party/py/morph_net/framework:conv2d_transpose_source_op_handler",
        "//third_party/py/morph_net/framework:conv_source_op_handler",
        "//third_party/py/morph_net/framework:generic_regularizers",
        "//third_party/py/morph_net/framework:matmul_source_op_handler",
        "//third_party/py/morph_net/framework:op_handler_decorator",
        "//third_party/py/morph_net/framework:op_handlers",
        "//third_party/py/morph_net/framework:op_regularizer_manager",
        "//third_party/py/tensorflow",
    ],
)

py_test(
    name = "activation_regularizer_test",
    srcs = ["activation_regularizer_test.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":activation_regularizer",
        ":resource_function",
        "//learning/brain/public:disable_tf2",  # build_cleaner: keep; go/disable_tf2
        "//third_party/py/absl/testing:parameterized",
        "//third_party/py/morph_net/testing:dummy_decorator",
        "//third_party/py/numpy",
        "//third_party/py/tensorflow",
        "//third_party/tensorflow/contrib/slim",
    ],
)

py_library(
    name = "cost_calculator",
    srcs = ["cost_calculator.py"],
    strict_deps = False,
    type_checking = True,
    deps = ["//third_party/py/tensorflow"],
)

py_test(
    name = "cost_calculator_test",
    srcs = ["cost_calculator_test.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":cost_calculator",
        ":resource_function",
        "//learning/brain/public:disable_tf2",  # build_cleaner: keep; go/disable_tf2
        "//third_party/py/absl/testing:parameterized",
        "//third_party/py/morph_net/framework:batch_norm_source_op_handler",
        "//third_party/py/morph_net/framework:concat_op_handler",
        "//third_party/py/morph_net/framework:grouping_op_handler",
        "//third_party/py/morph_net/framework:op_regularizer_manager",
        "//third_party/py/morph_net/framework:output_non_passthrough_op_handler",
        "//third_party/py/morph_net/testing:add_concat_model_stub",
        "//third_party/py/tensorflow",
        "//third_party/tensorflow/contrib/framework:framework_py",
        "//third_party/tensorflow/contrib/layers:layers_py",
    ],
)

py_library(
    name = "flop_regularizer",
    srcs = ["flop_regularizer.py"],
    strict_deps = False,
    type_checking = True,
    deps = [
        ":cost_calculator",
        ":logistic_sigmoid_regularizer",
        ":resource_function",
        "//third_party/py/morph_net/framework:batch_norm_source_op_handler",
        "//third_party/py/morph_net/framework:conv2d_transpose_source_op_handler",
        "//third_party/py/morph_net/framework:conv_source_op_handler",
        "//third_party/py/morph_net/framework:generic_regularizers",
        "//third_party/py/morph_net/framework:matmul_source_op_handler",
        "//third_party/py/morph_net/framework:op_handler_decorator",
        "//third_party/py/morph_net/framework:op_handlers",
        "//third_party/py/morph_net/framework:op_regularizer_manager",
        "//third_party/py/tensorflow",
    ],
)

py_test(
    name = "flop_regularizer_test",
    srcs = ["flop_regularizer_test.py"],
    shard_count = 2,
    strict_deps = False,
    type_checking = False,
    deps = [
        ":flop_regularizer",
        ":resource_function",
        "//learning/brain/contrib/slim/nets:resnet_v1",
        "//learning/brain/public:disable_tf2",  # build_cleaner: keep; go/disable_tf2
        "//third_party/py/absl/testing:parameterized",
        "//third_party/py/morph_net/probabilistic_gating:activation_gating",
        "//third_party/py/morph_net/testing:dummy_decorator",
        "//third_party/py/numpy",
        "//third_party/py/tensorflow",
        "//third_party/tensorflow/contrib/layers:layers_py",
        "//third_party/tensorflow/contrib/slim",
        "//third_party/tensorflow/contrib/slim:nets",
    ],
)

py_library(
    name = "latency_regularizer",
    srcs = ["latency_regularizer.py"],
    strict_deps = False,
    type_checking = True,
    deps = [
        ":cost_calculator",
        ":logistic_sigmoid_regularizer",
        ":resource_function",
        "//third_party/py/morph_net/framework:batch_norm_source_op_handler",
        "//third_party/py/morph_net/framework:conv2d_transpose_source_op_handler",
        "//third_party/py/morph_net/framework:conv_source_op_handler",
        "//third_party/py/morph_net/framework:generic_regularizers",
        "//third_party/py/morph_net/framework:matmul_source_op_handler",
        "//third_party/py/morph_net/framework:op_handler_decorator",
        "//third_party/py/morph_net/framework:op_handlers",
        "//third_party/py/morph_net/framework:op_regularizer_manager",
        "//third_party/py/tensorflow",
    ],
)

py_test(
    name = "latency_regularizer_test",
    srcs = ["latency_regularizer_test.py"],
    shard_count = 4,
    strict_deps = False,
    type_checking = False,
    deps = [
        ":flop_regularizer",
        ":latency_regularizer",
        ":model_size_regularizer",
        ":resource_function",
        "//learning/brain/contrib/slim/nets:inception",
        "//learning/brain/public:disable_tf2",  # build_cleaner: keep; go/disable_tf2
        "//third_party/py/absl/testing:parameterized",
        "//third_party/py/tensorflow",
        "//third_party/tensorflow/contrib/layers:layers_py",
        "//third_party/tensorflow/contrib/slim",
        "//third_party/tensorflow/contrib/slim:nets",
    ],
)

py_library(
    name = "model_size_regularizer",
    srcs = ["model_size_regularizer.py"],
    strict_deps = False,
    type_checking = True,
    deps = [
        ":cost_calculator",
        ":logistic_sigmoid_regularizer",
        ":resource_function",
        "//third_party/py/morph_net/framework:batch_norm_source_op_handler",
        "//third_party/py/morph_net/framework:conv2d_transpose_source_op_handler",
        "//third_party/py/morph_net/framework:conv_source_op_handler",
        "//third_party/py/morph_net/framework:generic_regularizers",
        "//third_party/py/morph_net/framework:matmul_source_op_handler",
        "//third_party/py/morph_net/framework:op_handler_decorator",
        "//third_party/py/morph_net/framework:op_handlers",
        "//third_party/py/morph_net/framework:op_regularizer_manager",
        "//third_party/py/tensorflow",
    ],
)

py_test(
    name = "model_size_regularizer_test",
    srcs = ["model_size_regularizer_test.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":model_size_regularizer",
        ":resource_function",
        "//learning/brain/public:disable_tf2",  # build_cleaner: keep; go/disable_tf2
        "//third_party/py/absl/testing:parameterized",
        "//third_party/py/morph_net/testing:dummy_decorator",
        "//third_party/py/tensorflow",
        "//third_party/tensorflow/contrib/slim",
    ],
)

py_library(
    name = "resource_function",
    srcs = ["resource_function.py"],
    strict_deps = False,
    type_checking = True,
    deps = [
        ":cost_calculator",
        "//third_party/py/morph_net/framework:op_handler_util",
        "//third_party/py/numpy",
        "//third_party/py/tensorflow",
    ],
)

py_test(
    name = "resource_function_test",
    srcs = ["resource_function_test.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":resource_function",
        "//learning/brain/public:disable_tf2",  # build_cleaner: keep; go/disable_tf2
        "//third_party/py/absl/testing:parameterized",
        "//third_party/py/numpy",
        "//third_party/py/tensorflow",
        "//third_party/tensorflow/contrib/layers:layers_py",
        "//third_party/tensorflow/python/framework:for_generated_wrappers",
    ],
)

py_library(
    name = "logistic_sigmoid_regularizer",
    srcs = ["logistic_sigmoid_regularizer.py"],
    strict_deps = False,
    type_checking = True,
    deps = [
        "//third_party/py/morph_net/framework:generic_regularizers",
        "//third_party/py/morph_net/framework:logistic_sigmoid_source_op_handler",
        "//third_party/py/morph_net/framework:op_handler_decorator",
        "//third_party/py/morph_net/framework:op_handlers",
        "//third_party/py/morph_net/framework:op_regularizer_manager",
        "//third_party/py/morph_net/framework:probabilistic_grouping_regularizer",
        "//third_party/py/six",
        "//third_party/py/tensorflow",
    ],
)

py_test(
    name = "logistic_sigmoid_regularizers_test",
    srcs = ["logistic_sigmoid_regularizers_test.py"],
    strict_deps = False,
    type_checking = False,
    deps = [
        ":flop_regularizer",
        ":logistic_sigmoid_regularizer",
        ":model_size_regularizer",
        "//learning/brain/public:disable_tf2",  # build_cleaner: keep; go/disable_tf2
        "//third_party/py/absl/testing:parameterized",
        "//third_party/py/morph_net/network_regularizers:resource_function",
        "//third_party/py/morph_net/probabilistic_gating:activation_gating",
        "//third_party/py/tensorflow",
    ],
)
