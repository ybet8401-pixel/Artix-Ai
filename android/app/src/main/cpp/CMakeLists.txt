cmake_minimum_required(VERSION 3.22.1)
project("artix_native")

add_library(
    artix_native
    SHARED
    artix_image_native.cpp
)

find_library(log-lib log)
find_library(jnigraphics-lib jnigraphics)

target_link_libraries(
    artix_native
    ${log-lib}
    ${jnigraphics-lib}
)
