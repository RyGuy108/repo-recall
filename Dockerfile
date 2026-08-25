FROM debian:bookworm-slim AS build

RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential ca-certificates cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /source
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src
COPY tests ./tests
RUN cmake -S . -B /build -DCMAKE_BUILD_TYPE=Release -DREPORECALL_BUILD_TESTS=OFF \
    && cmake --build /build --parallel

FROM debian:bookworm-slim AS runtime

RUN useradd --create-home --uid 10001 reporecall
COPY --from=build /build/reporecall /usr/local/bin/reporecall
USER reporecall
EXPOSE 8080
ENTRYPOINT ["reporecall"]
