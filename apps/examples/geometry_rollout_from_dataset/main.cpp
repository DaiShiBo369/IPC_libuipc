#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/affine_body_constitution.h>
#include <uipc/builtin/attribute_name.h>
#include <uipc/builtin/constants.h>
#include <fstream>
#include <filesystem>

namespace
{
uipc::Matrix3x3 skew_matrix(const uipc::Vector3& vector)
{
    uipc::Matrix3x3 matrix;
    matrix << 0, -vector.z(), vector.y(), vector.z(), 0, -vector.x(), -vector.y(), vector.x(), 0;
    return matrix;
}

uipc::geometry::SimplicialComplex prepare_collision_mesh(uipc::geometry::SimplicialComplex mesh)
{
    using namespace uipc::geometry;

    label_surface(mesh);
    if(mesh.dim() == 3)
    {
        label_triangle_orient(mesh);
        return flip_inward_triangles(mesh);
    }
    return mesh;
}
}  // namespace

int main(int argc, char** argv)
{
    using namespace uipc;
    using namespace uipc::core;
    using namespace uipc::geometry;
    using namespace uipc::constitution;
    namespace fs = std::filesystem;

    if(argc < 3)
    {
        fmt::println("Usage: {} <scene_manifest.json> <output_dir> [backend=cuda]", argv[0]);
        return 1;
    }

    fs::path manifest_path = argv[1];
    fs::path output_dir    = argv[2];
    std::string backend    = argc >= 4 ? argv[3] : "cuda";

    std::ifstream ifs(manifest_path);
    if(!ifs)
    {
        fmt::println(stderr, "Failed to open manifest: {}", manifest_path.string());
        return 2;
    }

    Json manifest;
    ifs >> manifest;

    logger::set_level(spdlog::level::info);
    fs::create_directories(output_dir);

    Engine engine{backend, output_dir.string()};
    World  world{engine};

    auto config                             = Scene::default_config();
    config["gravity"]                       = Vector3{0, -9.81, 0};
    config["contact"]["friction"]["enable"] = true;
    config["contact"]["enable"]             = true;
    config["dt"]                            = manifest.value("dt", 0.01);

    Scene scene{config};
    AffineBodyConstitution abd;
    scene.constitution_tabular().insert(abd);
    scene.contact_tabular().default_model(0.3, 1.0_GPa);
    auto default_contact = scene.contact_tabular().default_element();

    Json objects_meta = Json::array();
    int object_index  = 0;

    for(const auto& obj : manifest["objects"])
    {
        fs::path mesh_path = obj["mesh_path"].get<std::string>();
        Float scale        = obj.value("scale", 1.0);

        Transform pre = Transform::Identity();
        pre.scale(scale);
        SimplicialComplexIO io{pre};
        auto oriented_sc = prepare_collision_mesh(io.read(mesh_path.string()));

        abd.apply_to(oriented_sc, 1.0_MPa);
        default_contact.apply_to(oriented_sc);

        Vector3 position = Vector3::Zero();
        position[0]      = obj["translation"][0].get<Float>();
        position[1]      = obj["translation"][1].get<Float>();
        position[2]      = obj["translation"][2].get<Float>();

        Vector3 linear_velocity = Vector3::Zero();
        linear_velocity[0]      = obj["linear_velocity"][0].get<Float>();
        linear_velocity[1]      = obj["linear_velocity"][1].get<Float>();
        linear_velocity[2]      = obj["linear_velocity"][2].get<Float>();

        Vector3 angular_velocity = Vector3::Zero();
        angular_velocity[0]      = obj["angular_velocity"][0].get<Float>();
        angular_velocity[1]      = obj["angular_velocity"][1].get<Float>();
        angular_velocity[2]      = obj["angular_velocity"][2].get<Float>();

        Transform t = Transform::Identity();
        t.translate(position);
        view(oriented_sc.transforms())[0] = t.matrix();

        Matrix4x4 transform_velocity                 = Matrix4x4::Zero();
        transform_velocity.block<3, 3>(0, 0)         = skew_matrix(angular_velocity);
        transform_velocity.block<3, 1>(0, 3)         = linear_velocity;
        auto instance_velocity                       = oriented_sc.instances().find<Matrix4x4>(builtin::velocity);
        view(*instance_velocity)[0]                  = transform_velocity;

        auto scene_obj = scene.objects().create(fmt::format("obj_{:02}", object_index));
        scene_obj->geometries().create(oriented_sc);

        Json m;
        m["object_index"] = object_index;
        m["mesh_id"]      = obj["mesh_id"];
        m["family"]       = obj["family"];
        m["mesh_path"]    = obj["mesh_path"];
        m["scale"]        = scale;
        m["translation"]  = obj["translation"];
        m["linear_velocity"] = obj["linear_velocity"];
        m["angular_velocity"] = obj["angular_velocity"];
        objects_meta.push_back(m);
        object_index++;
    }

    auto ground_obj = scene.objects().create("ground");
    ground_obj->geometries().create(geometry::ground(-0.8));

    world.init(scene);
    SceneIO sio{scene};
    sio.write_surface((output_dir / "scene_surface_0000.obj").string());
    world.dump();

    int num_frames = manifest.value("num_frames", 40);
    for(int frame = 0; frame < num_frames; ++frame)
    {
        world.advance();
        world.retrieve();
        world.dump();
        sio.write_surface((output_dir / fmt::format("scene_surface_{:04}.obj", world.frame())).string());
        fmt::println("frame: {}", world.frame());
    }

    Json meta;
    meta["scene_id"]          = manifest.value("scene_id", 0);
    meta["random_seed"]       = manifest.value("random_seed", 0);
    meta["dt"]                = manifest.value("dt", 0.01);
    meta["num_pseudo_frames"] = num_frames;
    meta["simulator"]         = "libuipc_cpp";
    meta["backend"]           = backend;
    meta["objects"]           = objects_meta;
    meta["format_note"]       = "OBJ sequence + meta.json, aligned conceptually with geometry_pretrain_factory rollout payload";

    std::ofstream ofs(output_dir / "meta.json");
    ofs << meta.dump(2);
    return 0;
}
