include(uipc_utils)

set(app_name geometry_rollout_from_dataset)

add_executable(${app_name})
target_sources(${app_name} PRIVATE "main.cpp")
target_link_libraries(${app_name} PRIVATE uipc::uipc app)
target_compile_features(${app_name} PRIVATE cxx_std_20)

uipc_target_set_relative_source_file(${app_name})
uipc_target_set_output_directory(${app_name})
uipc_target_add_backend_dependency(${app_name})
set_property(TARGET ${app_name} PROPERTY FOLDER "apps/examples")
