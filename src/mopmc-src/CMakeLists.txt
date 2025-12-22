set(dir "${CMAKE_CURRENT_SOURCE_DIR}")

add_subdirectory(auxiliary)
add_subdirectory(convex-functions)
add_subdirectory(helper)
add_subdirectory(optimizers)
add_subdirectory(queries)
add_subdirectory(solvers)

list(
        APPEND Sources
        "${dir}/Printer.h"
        "${dir}/QueryData.h"
        "${dir}/QueryOptions.h"
        "${dir}/Runner.cpp"
        "${dir}/Runner.h"
        "${dir}/Transformation.cpp"
        "${dir}/Transformation.h"
        "${dir}/ModelBuilder.cpp"
        "${dir}/ModelBuilder.h"
        "${dir}/Exporter.cpp"
        "${dir}/Exporter.h"
)

set(Sources "${Sources}" PARENT_SCOPE)
