#include <app/app.h>
#include <uipc/uipc.h>
#include <uipc/constitution/stable_neo_hookean.h>
#include <uipc/builtin/attribute_name.h>
#include <uipc/builtin/constants.h>
#include <fstream>
#include <filesystem>

namespace
{
uipc::geometry::SimplicialComplex prepare_fem_mesh(uipc::geometry::SimplicialComplex mesh)
{
    using namespace uipc::geometry;

    label_surface(mesh);
    if(mesh.dim() == 3)
        label_triangle_orient(mesh);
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
    config["dt"]                            = manifest.value("dt", 0.005);
    config["contact"]["d_hat"]              = manifest.value("d_hat", 0.01);

    Scene scene{config};
    StableNeoHookean snh;
    scene.constitution_tabular().insert(snh);
    scene.contact_tabular().default_model(0.01, 1.0_GPa);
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
        auto fem_mesh = prepare_fem_mesh(io.read(mesh_path.string()));

        if(fem_mesh.dim() != 3)
        {
            fmt::println(stderr, "FEM runner requires tetrahedral .msh input, got dim={} from {}",
                         fem_mesh.dim(),
                         mesh_path.string());
            return 3;
        }

        Float youngs_modulus = obj.value("youngs_modulus", 1.2e5);
        Float poisson_ratio  = obj.value("poisson_ratio", 0.45);
        Float mass_density   = obj.value("mass_density", 1000.0);
        auto  moduli         = ElasticModuli::youngs_poisson(youngs_modulus, poisson_ratio);

        snh.apply_to(fem_mesh, moduli, mass_density);
        default_contact.apply_to(fem_mesh);

        Vector3 position = Vector3::Zero();
        position[0]      = obj["translation"][0].get<Float>();
        position[1]      = obj["translation"][1].get<Float>();
        position[2]      = obj["translation"][2].get<Float>();

        Vector3 linear_velocity = Vector3::Zero();
        linear_velocity[0]      = obj["linear_velocity"][0].get<Float>();
        linear_velocity[1]      = obj["linear_velocity"][1].get<Float>();
        linear_velocity[2]      = obj["linear_velocity"][2].get<Float>();

        Transform t = Transform::Identity();
        t.translate(position);
        view(fem_mesh.transforms())[0] = t.matrix();

        auto velocity_attr = fem_mesh.vertices().find<Vector3>(builtin::velocity);
        auto velocity_view = view(*velocity_attr);
        std::ranges::fill(velocity_view, linear_velocity);

        auto scene_obj = scene.objects().create(fmt::format("soft_{:02}", object_index));
        scene_obj->geometries().create(fem_mesh);

        Json m;
        m["object_index"]    = object_index;
        m["mesh_id"]         = obj["mesh_id"];
        m["mesh_path"]       = obj["mesh_path"];
        m["scale"]           = scale;
        m["translation"]     = obj["translation"];
        m["linear_velocity"] = obj["linear_velocity"];
        m["youngs_modulus"]  = youngs_modulus;
        m["poisson_ratio"]   = poisson_ratio;
        m["mass_density"]    = mass_density;
        objects_meta.push_back(m);
        object_index++;
    }

    auto ground_obj = scene.objects().create("ground");
    ground_obj->geometries().create(geometry::ground(-0.8));

    world.init(scene);
    if(!world.is_valid())
    {
        fmt::println(stderr, "World is not valid after init.");
        return 4;
    }

    SceneIO sio{scene};
    sio.write_surface((output_dir / "scene_surface_0000.obj").string());
    world.dump();

    int num_frames = manifest.value("num_frames", 120);
    for(int frame = 0; frame < num_frames; ++frame)
    {
        world.advance();
        if(!world.is_valid())
        {
            fmt::println(stderr, "World became invalid at frame {}.", world.frame());
            return 5;
        }
        world.retrieve();
        world.dump();
        sio.write_surface((output_dir / fmt::format("scene_surface_{:04}.obj", world.frame())).string());
        fmt::println("frame: {}", world.frame());
    }

    Json meta;
    meta["scene_id"]          = manifest.value("scene_id", 0);
    meta["random_seed"]       = manifest.value("random_seed", 0);
    meta["dt"]                = manifest.value("dt", 0.005);
    meta["num_pseudo_frames"] = num_frames;
    meta["simulator"]         = "libuipc_cpp_fem";
    meta["backend"]           = backend;
    meta["material_model"]    = "StableNeoHookean";
    meta["objects"]           = objects_meta;
    meta["format_note"]       = "FEM deformable OBJ sequence + meta.json";

    std::ofstream ofs(output_dir / "meta.json");
    ofs << meta.dump(2);
    return 0;
}
