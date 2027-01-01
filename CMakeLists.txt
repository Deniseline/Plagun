cmake_minimum_required(VERSION 3.18)
project(plugin_nnfast LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Путь к заголовочным файлам Lua из Solar2D Native (передаётся через -DLUA_INCLUDE_DIR=...)
set(LUA_INCLUDE_DIR "" CACHE PATH "Path to Solar2D Lua headers (lua.h, lauxlib.h)")

add_library(plugin_nnfast SHARED plugin_nnfast.cpp)

target_include_directories(plugin_nnfast PRIVATE ${LUA_INCLUDE_DIR})

# Максимальная оптимизация под ARM64/NEON
# Разрешаем символы lua_* при линковке — их подставит liblua.so из Solar2D при запуске
target_link_options(plugin_nnfast PRIVATE "-Wl,--unresolved-symbols=ignore-in-object-files")

target_compile_options(plugin_nnfast PRIVATE
    -O3
    -ffast-math
    -fno-exceptions
    -fno-rtti
    -fvisibility=hidden
)

find_library(LOG_LIB log)
if(LOG_LIB)
    target_link_libraries(plugin_nnfast PRIVATE ${LOG_LIB})
endif()

# Имя выходной библиотеки для Solar2D Android: libplugin_nnfast.so
set_target_properties(plugin_nnfast PROPERTIES
    OUTPUT_NAME "plugin_nnfast"
    PREFIX "lib"
)
