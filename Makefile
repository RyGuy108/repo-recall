CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -pthread
CPPFLAGS ?= -Iinclude
BUILD_DIR := build
SYNTHETIC_DOCUMENTS ?= 10000
SYNTHETIC_QUERIES ?= 1000
SYNTHETIC_DIMENSIONS ?= 128
SYNTHETIC_REPETITIONS ?= 3
HNSWLIB_DIR ?= .deps/hnswlib
HNSW_ENABLED ?= 0
ONNXRUNTIME_DIR ?= .deps/onnxruntime-1.29.0
GRPC_VERSION ?= 1.83.0
GRPC_SOURCE_DIR ?= .deps/grpc-source-$(GRPC_VERSION)
MODEL_ENV_STAMP := .venv/.reporecall-model-env
RELEASE_DATA := data/generated/github-cpp-release
RELEASE_MODEL := .deps/models/all-MiniLM-L6-v2-f7db80e
RELEASE_RESULTS := benchmarks/releases/v1.0.0.json

ifeq ($(HNSW_ENABLED),1)
CPPFLAGS += -DREPORECALL_WITH_HNSWLIB=1 -isystem $(HNSWLIB_DIR)
endif

CORE_SOURCES := \
	src/binary_io.cpp \
	src/bm25.cpp \
	src/corpus.cpp \
	src/dense_index.cpp \
	src/evaluator.cpp \
	src/grpc_service.cpp \
	src/hybrid.cpp \
	src/hnsw_index.cpp \
	src/query_encoder.cpp \
	src/search_service.cpp \
	src/service.cpp \
	src/tokenizer.cpp \
	src/types.cpp \
	src/snapshot.cpp
CORE_OBJECTS := $(CORE_SOURCES:%.cpp=$(BUILD_DIR)/%.o)
APP_OBJECT := $(BUILD_DIR)/src/main.o
TEST_OBJECT := $(BUILD_DIR)/tests/cpp/test_main.o
DEPENDENCIES := $(CORE_OBJECTS:.o=.d) $(APP_OBJECT:.o=.d) $(TEST_OBJECT:.o=.d)

.PHONY: all clean test check service-check sanitize service-sanitize thread-sanitize service-thread-sanitize sample synthetic-corpus benchmark-scale benchmark-report fetch-hnsw hnsw-build hnsw-check ann-build fetch-onnx model-env sample-model pretrained-model pretrained-sample-vectors onnx-build onnx-check pretrained-check fetch-grpc grpc-build grpc-check full-build full-check pretrained-grpc-check release-corpus release-report resume-release

all: $(BUILD_DIR)/reporecall

$(BUILD_DIR)/reporecall: $(CORE_OBJECTS) $(APP_OBJECT)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD_DIR)/reporecall_tests: $(CORE_OBJECTS) $(TEST_OBJECT)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(DEPENDENCIES)

test: $(BUILD_DIR)/reporecall_tests
	./$(BUILD_DIR)/reporecall_tests

sample:
	python3 tools/python/build_corpus.py \
		--issues data/sample/raw/issues.jsonl \
		--fixes data/sample/raw/fixes.jsonl \
		--output-dir data/sample/processed \
		--embedding-provider hashing \
		--embedding-dimensions 64 \
		--holdout-repository demo/scheduler \
		--overwrite

synthetic-corpus:
	python3 tools/python/generate_synthetic_corpus.py \
		--output-dir data/generated/synthetic \
		--documents $(SYNTHETIC_DOCUMENTS) \
		--queries $(SYNTHETIC_QUERIES) \
		--dimensions $(SYNTHETIC_DIMENSIONS) \
		--overwrite

benchmark-scale: all synthetic-corpus
	./$(BUILD_DIR)/reporecall compare \
		--documents data/generated/synthetic/documents.tsv \
		--queries data/generated/synthetic/queries.tsv \
		--document-vectors data/generated/synthetic/document_vectors.tsv \
		--query-vectors data/generated/synthetic/query_vectors.tsv \
		--top-k 10
	./$(BUILD_DIR)/reporecall benchmark \
		--documents data/generated/synthetic/documents.tsv \
		--queries data/generated/synthetic/queries.tsv \
		--document-vectors data/generated/synthetic/document_vectors.tsv \
		--query-vectors data/generated/synthetic/query_vectors.tsv \
		--mode dense --top-k 10 --repeat $(SYNTHETIC_REPETITIONS)

benchmark-report: all sample
	python3 tools/python/benchmark_matrix.py \
		--binary $(BUILD_DIR)/reporecall \
		--documents data/sample/processed/documents.tsv \
		--queries data/sample/processed/queries.tsv \
		--document-vectors data/sample/processed/document_vectors.tsv \
		--query-vectors data/sample/processed/query_vectors.tsv \
		--top-k 3 --repeat 100 \
		--output benchmarks/generated/sample.json

fetch-hnsw:
	@if [ ! -f "$(HNSWLIB_DIR)/hnswlib/hnswlib.h" ]; then \
		git clone --depth 1 --branch v0.9.0 https://github.com/nmslib/hnswlib.git "$(HNSWLIB_DIR)"; \
	fi

hnsw-build: fetch-hnsw
	$(MAKE) clean
	$(MAKE) HNSW_ENABLED=1 all

hnsw-check: hnsw-build sample
	$(MAKE) HNSW_ENABLED=1 test
	./$(BUILD_DIR)/reporecall ann-compare \
		--documents data/sample/processed/documents.tsv \
		--queries data/sample/processed/queries.tsv \
		--document-vectors data/sample/processed/document_vectors.tsv \
		--query-vectors data/sample/processed/query_vectors.tsv \
		--top-k 3 --hnsw-ef-search 50

ann-build: fetch-hnsw
	cmake -S . -B build-ann -DCMAKE_BUILD_TYPE=Release \
		-DREPORECALL_ENABLE_HNSW=ON \
		"-DREPORECALL_HNSW_SOURCE=$(abspath $(HNSWLIB_DIR))"
	cmake --build build-ann --parallel 4

fetch-onnx:
	python3 tools/python/fetch_onnxruntime.py --output $(ONNXRUNTIME_DIR)

model-env: $(MODEL_ENV_STAMP)

$(MODEL_ENV_STAMP): requirements-model.txt
	python3 -m venv .venv
	.venv/bin/python -m pip install --requirement requirements-model.txt
	@touch $(MODEL_ENV_STAMP)

sample-model: sample model-env
	.venv/bin/python tools/python/train_projection.py \
		--documents data/sample/processed/documents.tsv \
		--queries data/sample/processed/queries.tsv \
		--output-dir models/generated/sample_projection \
		--input-dimensions 64 --output-dimensions 32 --overwrite

pretrained-model: model-env
	.venv/bin/python tools/python/fetch_pretrained_model.py \
		--output .deps/models/all-MiniLM-L6-v2-f7db80e

onnx-build: fetch-onnx
	cmake -S . -B build-onnx -DCMAKE_BUILD_TYPE=Release \
		-DREPORECALL_ENABLE_ONNX=ON "-DONNXRUNTIME_ROOT=$(abspath $(ONNXRUNTIME_DIR))"
	cmake --build build-onnx --parallel

onnx-check: onnx-build sample-model
	ctest --test-dir build-onnx --output-on-failure
	REPORECALL_BINARY=build-onnx/reporecall \
	REPORECALL_ONNX_MANIFEST=models/generated/sample_projection/manifest.json \
	REPORECALL_RUN_ONNX_TESTS=1 \
		python3 -m unittest tests/python/test_onnx.py

pretrained-check: onnx-build pretrained-model sample
	REPORECALL_BINARY=build-onnx/reporecall \
	REPORECALL_ONNX_MANIFEST=.deps/models/all-MiniLM-L6-v2-f7db80e/manifest.json \
	REPORECALL_RUN_ONNX_TESTS=1 \
		.venv/bin/python -m unittest tests/python/test_onnx.py

pretrained-sample-vectors: onnx-build pretrained-model sample
	build-onnx/reporecall export-vectors \
		--documents data/sample/processed/documents.tsv \
		--queries data/sample/processed/queries.tsv \
		--document-output .deps/models/all-MiniLM-L6-v2-f7db80e/document_vectors.tsv \
		--query-output .deps/models/all-MiniLM-L6-v2-f7db80e/query_vectors.tsv \
		--query-encoder onnx \
		--model-manifest .deps/models/all-MiniLM-L6-v2-f7db80e/manifest.json \
		--batch-size 4

fetch-grpc:
	@if [ ! -f "$(GRPC_SOURCE_DIR)/CMakeLists.txt" ]; then \
		git clone --depth 1 --branch v$(GRPC_VERSION) \
			https://github.com/grpc/grpc.git "$(GRPC_SOURCE_DIR)"; \
		git -C "$(GRPC_SOURCE_DIR)" submodule update --init --depth 1 --recommend-shallow \
			third_party/abseil-cpp third_party/boringssl-with-bazel \
			third_party/cares/cares third_party/protobuf third_party/re2 third_party/zlib; \
	fi

grpc-build: fetch-grpc
	cmake -S . -B build-grpc -DCMAKE_BUILD_TYPE=Release \
		-DREPORECALL_ENABLE_GRPC=ON \
		-DREPORECALL_ENABLE_ONNX=OFF \
		"-DREPORECALL_GRPC_SOURCE=$(abspath $(GRPC_SOURCE_DIR))"
	cmake --build build-grpc --parallel 4

grpc-check: grpc-build sample
	ctest --test-dir build-grpc --output-on-failure
	REPORECALL_BINARY=build-grpc/reporecall REPORECALL_RUN_GRPC_TESTS=1 \
		python3 -m unittest tests/python/test_grpc.py

full-build: fetch-grpc fetch-onnx
	cmake -S . -B build-grpc -DCMAKE_BUILD_TYPE=Release \
		-DREPORECALL_ENABLE_GRPC=ON \
		-DREPORECALL_ENABLE_ONNX=ON \
		"-DONNXRUNTIME_ROOT=$(abspath $(ONNXRUNTIME_DIR))" \
		"-DREPORECALL_GRPC_SOURCE=$(abspath $(GRPC_SOURCE_DIR))"
	cmake --build build-grpc --parallel 4

full-check: full-build sample-model
	ctest --test-dir build-grpc --output-on-failure
	REPORECALL_BINARY=build-grpc/reporecall \
	REPORECALL_ONNX_MANIFEST=models/generated/sample_projection/manifest.json \
	REPORECALL_RUN_ONNX_TESTS=1 \
		python3 -m unittest tests/python/test_onnx.py
	REPORECALL_BINARY=build-grpc/reporecall \
	REPORECALL_GRPC_MODEL_MANIFEST=models/generated/sample_projection/manifest.json \
	REPORECALL_RUN_GRPC_TESTS=1 \
		python3 -m unittest tests/python/test_grpc.py

pretrained-grpc-check: full-build pretrained-sample-vectors
	REPORECALL_BINARY=build-grpc/reporecall \
	REPORECALL_GRPC_MODEL_MANIFEST=.deps/models/all-MiniLM-L6-v2-f7db80e/manifest.json \
	REPORECALL_RUN_GRPC_TESTS=1 \
		.venv/bin/python -m unittest tests/python/test_grpc.py

release-corpus:
	python3 tools/python/build_corpus.py \
		--issues $(RELEASE_DATA)/raw/issues.jsonl \
		--fixes $(RELEASE_DATA)/raw/fixes.jsonl \
		--output-dir $(RELEASE_DATA)/processed \
		--holdout-repository microsoft/onnxruntime \
		--train-ratio 0.70 --validation-ratio 0.15 \
		--embedding-provider none --overwrite

release-report:
	python3 tools/python/release_report.py \
		--version 1.0.0 \
		--corpus-manifest $(RELEASE_DATA)/processed/manifest.json \
		--acquisition-manifest $(RELEASE_DATA)/raw/merge-manifest.json \
		--parity $(RELEASE_DATA)/minilm/parity.json \
		--hybrid-tuning $(RELEASE_DATA)/minilm/hybrid-tuning.json \
		--benchmark-test $(RELEASE_DATA)/minilm/benchmark-test.json \
		--benchmark-holdout $(RELEASE_DATA)/minilm/benchmark-holdout.json \
		--hnsw-tuning $(RELEASE_DATA)/minilm/hnsw-tuning.json \
		--service-load $(RELEASE_DATA)/minilm/service-load.json \
		--encoder-benchmark $(RELEASE_DATA)/minilm/encoder-batch1.json \
		--encoder-benchmark $(RELEASE_DATA)/minilm/encoder-batch4.json \
		--output-json $(RELEASE_RESULTS) \
		--output-markdown benchmarks/RELEASE_RESULTS.md

resume-release: onnx-build pretrained-model ann-build release-corpus
	build-onnx/reporecall export-vectors \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--document-output $(RELEASE_DATA)/minilm/document_vectors.tsv \
		--query-output $(RELEASE_DATA)/minilm/query_vectors.tsv \
		--query-encoder onnx --model-manifest $(RELEASE_MODEL)/manifest.json \
		--batch-size 4
	.venv/bin/python tools/python/verify_pretrained_parity.py \
		--model-dir $(RELEASE_MODEL) \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--document-vectors $(RELEASE_DATA)/minilm/document_vectors.tsv \
		--query-vectors $(RELEASE_DATA)/minilm/query_vectors.tsv \
		--tolerance 1e-5 --output $(RELEASE_DATA)/minilm/parity.json
	build-onnx/reporecall build-index \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--document-vectors $(RELEASE_DATA)/minilm/document_vectors.tsv \
		--sparse-output $(RELEASE_DATA)/minilm/index.rrbm25 \
		--dense-output $(RELEASE_DATA)/minilm/index.rrdense --threads 4
	python3 tools/python/tune_hybrid.py \
		--binary build-onnx/reporecall \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--document-vectors $(RELEASE_DATA)/minilm/document_vectors.tsv \
		--query-vectors $(RELEASE_DATA)/minilm/query_vectors.tsv \
		--validation-split validation --evaluation-split test \
		--top-k 3 --output $(RELEASE_DATA)/minilm/hybrid-tuning.json
	python3 tools/python/benchmark_matrix.py \
		--binary build-onnx/reporecall \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--document-vectors $(RELEASE_DATA)/minilm/document_vectors.tsv \
		--query-vectors $(RELEASE_DATA)/minilm/query_vectors.tsv \
		--sparse-index $(RELEASE_DATA)/minilm/index.rrbm25 \
		--mapped-dense $(RELEASE_DATA)/minilm/index.rrdense \
		--split test --top-k 3 --repeat 500 --rrf-k 20 \
		--sparse-weight 1 --dense-weight 0.5 \
		--output $(RELEASE_DATA)/minilm/benchmark-test.json
	python3 tools/python/benchmark_matrix.py \
		--binary build-onnx/reporecall \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--document-vectors $(RELEASE_DATA)/minilm/document_vectors.tsv \
		--query-vectors $(RELEASE_DATA)/minilm/query_vectors.tsv \
		--sparse-index $(RELEASE_DATA)/minilm/index.rrbm25 \
		--mapped-dense $(RELEASE_DATA)/minilm/index.rrdense \
		--split repo_holdout --top-k 3 --repeat 500 --rrf-k 20 \
		--sparse-weight 1 --dense-weight 0.5 \
		--output $(RELEASE_DATA)/minilm/benchmark-holdout.json
	python3 tools/python/tune_hnsw.py \
		--binary build-ann/reporecall \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--document-vectors $(RELEASE_DATA)/minilm/document_vectors.tsv \
		--query-vectors $(RELEASE_DATA)/minilm/query_vectors.tsv \
		--validation-split validation --evaluation-split test \
		--evaluation-split repo_holdout --top-k 3 --repeat 200 \
		--output $(RELEASE_DATA)/minilm/hnsw-tuning.json
	build-onnx/reporecall benchmark-encoder \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--query-encoder onnx --model-manifest $(RELEASE_MODEL)/manifest.json \
		--split all --batch-size 1 --repeat 3 --warmup 1 \
		--output $(RELEASE_DATA)/minilm/encoder-batch1.json
	build-onnx/reporecall benchmark-encoder \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--query-encoder onnx --model-manifest $(RELEASE_MODEL)/manifest.json \
		--split all --batch-size 4 --repeat 3 --warmup 1 \
		--output $(RELEASE_DATA)/minilm/encoder-batch4.json
	python3 tools/python/service_benchmark.py \
		--binary build-onnx/reporecall \
		--documents $(RELEASE_DATA)/processed/documents.tsv \
		--queries $(RELEASE_DATA)/processed/queries.tsv \
		--sparse-index $(RELEASE_DATA)/minilm/index.rrbm25 \
		--mapped-dense $(RELEASE_DATA)/minilm/index.rrdense \
		--model-manifest $(RELEASE_MODEL)/manifest.json \
		--output $(RELEASE_DATA)/minilm/service-load.json \
		--split test --split repo_holdout \
		--concurrency 1 --concurrency 2 --concurrency 4 --concurrency 8 \
		--requests-per-point 24 --warmup 2 --workers 4 --queue-capacity 32 \
		--top-k 3 --rrf-k 20 --sparse-weight 1 --dense-weight 0.5
	$(MAKE) release-report

check: sample all test
	python3 -m unittest discover -s tests/python -p 'test_*.py'
	./$(BUILD_DIR)/reporecall evaluate \
		--documents data/sample/processed/documents.tsv \
		--queries data/sample/processed/queries.tsv \
		--document-vectors data/sample/processed/document_vectors.tsv \
		--query-vectors data/sample/processed/query_vectors.tsv \
		--mode hybrid --top-k 3

service-check: sample all test
	REPORECALL_RUN_SERVICE_TESTS=1 python3 -m unittest discover -s tests/python -p 'test_*.py'

sanitize:
	$(MAKE) clean
	$(MAKE) CXXFLAGS="-std=c++20 -O1 -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -pthread -fsanitize=address,undefined -fno-omit-frame-pointer" test

service-sanitize:
	$(MAKE) clean
	$(MAKE) CXXFLAGS="-std=c++20 -O1 -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -pthread -fsanitize=address,undefined -fno-omit-frame-pointer" all test
	REPORECALL_RUN_SERVICE_TESTS=1 python3 -m unittest discover -s tests/python -p 'test_*.py'

thread-sanitize:
	$(MAKE) clean
	$(MAKE) CXXFLAGS="-std=c++20 -O1 -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -pthread -fsanitize=thread -fno-omit-frame-pointer" test

service-thread-sanitize:
	$(MAKE) clean
	$(MAKE) CXXFLAGS="-std=c++20 -O1 -g -Wall -Wextra -Wpedantic -Wconversion -Wshadow -pthread -fsanitize=thread -fno-omit-frame-pointer" all test
	REPORECALL_RUN_SERVICE_TESTS=1 python3 -m unittest discover -s tests/python -p 'test_*.py'

clean:
	rm -rf $(BUILD_DIR)
