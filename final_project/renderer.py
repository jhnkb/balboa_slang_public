import slangpy as spy
import device
import buffer
import window
import math
from . import scene as hw2_scene
import time
import statistics
import numpy as np
import image
from PIL import Image
import os
from pathlib import Path
import imageio.v2 as imageio

def interpolate_transformation(transform_keyframes, t):
    # HW 2.4: implement this
    # Find the two keyframes surrounding t and linearly
    # interpolate the corresponding transformation parameters.
    #
    # Return a list of transformations in the same format
    # as the "transform" field in the scene JSON.
    if not transform_keyframes:
        return []

    interp_transforms = []

    t_leftneighbor = float("-inf")
    t_rightneighbor = float("inf")

    leftneighbor = None
    rightneighbor = None

    for keyframe in transform_keyframes:
        t_keyframe = keyframe["time"]

        if t_keyframe <= t and t_leftneighbor < t_keyframe:
            t_leftneighbor = t_keyframe
            leftneighbor = keyframe
        if t_keyframe >= t and t_rightneighbor > t_keyframe:
            t_rightneighbor = t_keyframe
            rightneighbor = keyframe

    if t_leftneighbor == t_rightneighbor:
        return rightneighbor["transform"]

    if leftneighbor is None:
        return rightneighbor["transform"]

    if rightneighbor is None:
        return leftneighbor["transform"]

    t_0 = t_leftneighbor
    t_1 = t_rightneighbor
    w = (t-t_0)/(t_1-t_0)

    #gets a list of dictionaries
    left_transform = leftneighbor["transform"]
    right_transform = rightneighbor["transform"]

    #go through the list of dictionaries one by one at the same time
    for left_item, right_item in zip(left_transform, right_transform):
        new_transform = dict()

        ##### SCALING #####
        if "scale" in left_item and "scale" in right_item:
            
            left_scale_vals = np.array(left_item["scale"])
            right_scale_vals = np.array(right_item["scale"])

            new_scale = (1-w)*left_scale_vals + w*right_scale_vals
            new_scale = new_scale.tolist()

            new_transform["scale"] = new_scale

        ##### TRANSLATRION #####
        if "translate" in left_item and "translate" in right_item:

            left_translate_vals = np.array(left_item["translate"])
            right_translate_vals = np.array(right_item["translate"])

            new_translate = (1-w)*left_translate_vals + w*right_translate_vals
            new_translate = new_translate.tolist()

            new_transform["translate"] = new_translate

        ##### ROTATEX ######
        elif "rotate_x" in left_item and "rotate_x" in right_item:
            left_rotate_val_degree = left_item["rotate_x"][0]
            right_rotate_val_degree = right_item["rotate_x"][0]

            rotations = []
            new_rotate = (1-w)*left_rotate_val_degree + w*right_rotate_val_degree
            rotations.append(new_rotate)

            new_transform["rotate_x"] = rotations

        ##### ROTATEY ######
        elif "rotate_y" in left_item and "rotate_y" in right_item:
            left_rotate_val_degree = left_item["rotate_y"][0]
            right_rotate_val_degree = right_item["rotate_y"][0]

            rotations = []
            new_rotate = (1-w)*left_rotate_val_degree + w*right_rotate_val_degree
            rotations.append(new_rotate)

            new_transform["rotate_y"] = rotations      

        ##### ROTATEZ ######
        elif "rotate_z" in left_item and "rotate_z" in right_item:
            left_rotate_val_degree = left_item["rotate_z"][0]
            right_rotate_val_degree = right_item["rotate_z"][0]

            rotations = []
            new_rotate = (1-w)*left_rotate_val_degree + w*right_rotate_val_degree
            rotations.append(new_rotate)

            new_transform["rotate_z"] = rotations

        ##### LOOKAT #####
        elif "lookat" in left_item and "lookat" in right_item:
            left_position = np.array(left_item["lookat"]["position"])
            left_target = np.array(left_item["lookat"]["target"])
            left_up = np.array(left_item["lookat"]["up"])

            right_position = np.array(right_item["lookat"]["position"])
            right_target = np.array(right_item["lookat"]["target"])
            right_up = np.array(right_item["lookat"]["up"])

            new_position = (1-w)*left_position + w*right_position
            new_target = (1-w)*left_target + w*right_target
            new_up = (1-w)*left_up + w*right_up

            new_position = list(new_position)
            new_target = list(new_target)
            new_up = list(new_up)

            new_transform["lookat"] = {
                "position": new_position,
                "target": new_target,
                "up": new_up
            }

        if new_transform:
            interp_transforms.append(new_transform)

    return interp_transforms

def create_Kd_texture(slang_device, material, scene_dir):
    if 'texture' in material:
        filename = os.path.join(scene_dir, material['texture'])
        rgba = np.asarray(
            Image.open(filename).convert('RGBA'),
            dtype=np.uint8)
    else:
        color = material['Kd']
        rgba = np.array(
            [[[*color, 1.0]]], dtype=np.float32)
        rgba = np.uint8(np.round(np.clip(rgba, 0, 1) * 255))

    height, width = rgba.shape[:2]

    return slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba8_unorm_srgb,
        usage=spy.TextureUsage.shader_resource,
        data=np.array(rgba, dtype=np.uint8, copy=True, order='C').ravel()
    )

def create_gpu_mesh(
    slang_device: spy.Device,
    mesh: hw2_scene.TriangleMesh,
    width: int,
    height: int
) -> dict:
        vertices = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertices, 'float3')
        vertex_normals = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_normals, 'float3')
        vertex_uvs = buffer.structured_typed_buffer_from_numpy(
            slang_device, mesh.vertex_uvs, 'float2')
        indices_host = np.ascontiguousarray(
            mesh.faces.reshape(-1), dtype=np.uint32)
        indices = slang_device.create_buffer(
            size=indices_host.nbytes,
            usage=spy.BufferUsage.index_buffer,
            data=indices_host
        )

        render_state = spy.RenderState({
            'viewports': [spy.Viewport.from_size(width, height)],
            'scissor_rects': [spy.ScissorRect.from_size(width, height)],
            'index_buffer': spy.BufferOffsetPair(indices),
            'index_format': spy.IndexFormat.uint32,
        })

        return {
            'vertices': vertices,
            'indices': indices,
            'vertex_normals': vertex_normals,
            'vertex_uvs': vertex_uvs,
            'render_state': render_state,
            'face_count': len(mesh.faces)
        }

def record_animation(
    slang_device: spy.Device,
    color_image: spy.Texture,
    render_frame,
    output: str,
    duration: float,
    fps: int
) -> None:

    output = Path(output)
    frame_count = math.ceil(duration * fps)

    output.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio.get_writer(
        str(output), fps=fps, codec='libx264',
        pixelformat='yuv420p', macro_block_size=1
    )

    with writer:
        for frame in range(frame_count):
            t = frame / fps

            command_encoder = slang_device.create_command_encoder()

            render_frame(command_encoder, t)

            submission = slang_device.submit_command_buffer(
                command_encoder.finish()
            )
            slang_device.wait_for_submit(submission)

            rgb = color_image.to_numpy()[:, :, :3]
            rgb = np.clip(rgb, 0.0, 1.0)

            # sRGB conversion
            rgb = np.where(
                rgb <= 0.0031308,
                12.92 * rgb,
                1.055 * np.power(rgb, 1.0 / 2.4) - 0.055
            )

            rgb = np.ascontiguousarray(
                (rgb * 255.0 + 0.5).astype(np.uint8)
            )

            writer.append_data(rgb)

            print(f"Frame {frame + 1}/{frame_count}")

    print(f"Saved {output}")    

def render(args):
    slang_device = spy.create_device()
    program = slang_device.load_program(
        "final_project/shaders/stylized.slang",
        ["vertex_main", "fragment_main"]
    )
    outline_program = slang_device.load_program(
        "final_project/shaders/outline.slang",
        ["vertex_main", "fragment_main"]
    )
    title_program = slang_device.load_program(
            "final_project/shaders/title.slang",
            ["vertex_main", "fragment_main"]
    )

    scene = hw2_scene.parse_scene(args.scene)
    camera = scene.camera
    width = camera.resolution[0]
    height = camera.resolution[1]
    a = width / height

    # Upload meshes to GPU
    gpu_meshes = []
    for mesh in scene.meshes:
        mesh_center_pos = np.mean(mesh.vertices, axis=0)
        mesh_center_pos_homog = np.append(mesh_center_pos, 1)
        medium = None
        low = None
        high = create_gpu_mesh(slang_device, mesh, width, height)
        if mesh.lod_medium is not None:
            medium = create_gpu_mesh(slang_device, mesh.lod_medium, width, height)
        if mesh.lod_low is not None:
            low = create_gpu_mesh(slang_device, mesh.lod_low, width, height)

        dictionary = {'high': high, 'medium': medium, 'low': low, 'center': mesh_center_pos_homog}

        gpu_meshes.append(dictionary)

    color_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.rgba32_float,
        usage=(spy.TextureUsage.render_target |
               spy.TextureUsage.shader_resource |
               spy.TextureUsage.copy_source)
    )

    depth_image = slang_device.create_texture(
        width=width,
        height=height,
        format=spy.Format.d32_float,
        usage=spy.TextureUsage.depth_stencil
    )
    color_view = color_image.create_view()
    depth_view = depth_image.create_view()

    pipeline = slang_device.create_render_pipeline(
        program=program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({"format": color_image.format})
        ],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    outline_pipeline = slang_device.create_render_pipeline(
        program=outline_program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({"format": color_image.format})
        ],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": True,
            "depth_write_enable": True,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.front
        }),
    )

    title_pipeline = slang_device.create_render_pipeline(
        program=title_program,
        input_layout=None,
        primitive_topology=spy.PrimitiveTopology.triangle_list,
        targets=[
            spy.ColorTargetDesc({
                "format": color_image.format,
                "enable_blend": True,
                "color": spy.AspectBlendDesc({
                    "src_factor": spy.BlendFactor.src_alpha,
                    "dst_factor": spy.BlendFactor.inv_src_alpha,
                    "op": spy.BlendOp.add
                }),
                "alpha": spy.AspectBlendDesc({
                    "src_factor": spy.BlendFactor.one,
                    "dst_factor": spy.BlendFactor.inv_src_alpha,
                    "op": spy.BlendOp.add
                })
            })
        ],
        depth_stencil=spy.DepthStencilDesc({
            "format": spy.Format.d32_float,
            "depth_test_enable": False,
            "depth_write_enable": False,
            "depth_func": spy.ComparisonFunc.less,
        }),
        rasterizer=spy.RasterizerDesc({
            "cull_mode": spy.CullMode.none
        }),
    )

    render_pass_desc = spy.RenderPassDesc({
        'color_attachments': [
            spy.RenderPassColorAttachment({
                'view': color_view,
                'load_op': spy.LoadOp.clear,
                'store_op': spy.StoreOp.store,
                'clear_value': spy.float4(\
                    scene.background[0],
                    scene.background[1], 
                    scene.background[2], 1.0),
            })
        ],
        'depth_stencil_attachment': spy.RenderPassDepthStencilAttachment({
            'view': depth_view,
            'depth_load_op': spy.LoadOp.clear,
            'depth_store_op': spy.StoreOp.dont_care,
            'depth_clear_value': 1.0,
        }),
    })

    clip_projection = np.array([
        [1 / (camera.s * a), 0, 0, 0],
        [0, 1 / camera.s, 0, 0],
        [0, 0, -1, -camera.z_near],
        [0, 0, -1, 0],
    ], dtype=np.float32)

    Kd_textures = [
        create_Kd_texture(slang_device,
                          mesh.material,
                          os.path.dirname(args.scene))
        for mesh in scene.meshes
    ]

    Kd_sampler = slang_device.create_sampler()

    title_texture = create_Kd_texture(
        slang_device,
        {"texture": "../assets/title.png"},
        os.path.dirname(args.scene)
    )

    title_render_state = spy.RenderState({
        'viewports': [spy.Viewport.from_size(width, height)],
        'scissor_rects': [spy.ScissorRect.from_size(width, height)]
    })


    def render_frame(command_encoder, t):
        t = t % scene.duration
        # HW 2.7 TODO: compute cam_to_world and view matrix
        # remember to handle animation if keyframes exist
        cam_to_world = np.zeros((4, 4), dtype=np.float32)
        view_matrix = np.zeros((4, 4), dtype=np.float32)

        if camera.transform_keyframes:
            camera_transforms = interpolate_transformation(camera.transform_keyframes, t)
            cam_to_world = hw2_scene.compose_transformations(camera_transforms)
        else:
            cam_to_world = camera.cam_to_world

        view_matrix = np.linalg.inv(cam_to_world)

        render_pass = command_encoder.begin_render_pass(render_pass_desc)

        for mesh, gpu_mesh, Kd_texture in zip(scene.meshes, gpu_meshes, Kd_textures):
            # HW 2.7 TODO: compute the model matrix
            # remember to handle animation if keyframes exist
            model_matrix = np.zeros((4, 4), dtype=np.float32)

            # check if the mesh has animation keyframes
            if mesh.transform_keyframes:
                mesh_transforms = interpolate_transformation(mesh.transform_keyframes, t)
                model_matrix = hw2_scene.compose_transformations(mesh_transforms)
            #if there are no keyframes, then it doesnt move, use the mesh orig M matrix
            else:
                model_matrix = mesh.model_matrix

            amplitude = mesh.material['bounce_amplitude']
            frequency = mesh.material['bounce_frequency']

            if amplitude > 0:
                translation_matrix = np.eye(4, dtype=np.float32)
                y = amplitude * math.sin(2 * math.pi * frequency * t)
                translation_matrix[1][3] = y
                model_matrix = translation_matrix @ model_matrix

            camera_pos = cam_to_world[:3,3]
            mesh_center_pos_homog = gpu_mesh['center']
            mesh_center_model = model_matrix @ mesh_center_pos_homog
            mesh_center = mesh_center_model[:3]

            camera_mesh_distance = np.linalg.norm(camera_pos - mesh_center)

            selected_gpu_mesh = gpu_mesh['high']

            if camera_mesh_distance < 5:
                selected_gpu_mesh = gpu_mesh['high']
            elif camera_mesh_distance >= 5 and camera_mesh_distance < 10 and gpu_mesh['medium'] is not None:
                selected_gpu_mesh = gpu_mesh['medium']
            elif camera_mesh_distance >= 10 and gpu_mesh['low'] is not None:
                selected_gpu_mesh = gpu_mesh['low']

            normal_matrix = np.linalg.inv(model_matrix[:3, :3]).T
            normal_matrix = np.asarray(normal_matrix, dtype=np.float32)

            MVP = clip_projection @ view_matrix @ model_matrix

            root = render_pass.bind_pipeline(pipeline)
            cursor = spy.ShaderCursor(root)

            cursor.find_field("MVP").write(spy.float4x4(MVP))
            cursor.find_field("model_matrix").write(spy.float4x4(model_matrix))
            cursor.find_field("normal_matrix").write(spy.float3x3(normal_matrix))
            cursor.find_field("vertices").write(selected_gpu_mesh['vertices'])
            cursor.find_field("vertex_normals").write(selected_gpu_mesh['vertex_normals'])
            cursor.find_field("vertex_uvs").write(selected_gpu_mesh['vertex_uvs'])

            cursor.find_field("light_dir").write(spy.float3(scene.light_dir))
            cursor.find_field("light_color").write(spy.float3(scene.light_color))
            cursor.find_field("camera_position").write(
                spy.float3(cam_to_world[:3, 3]))

            cursor.find_field("Kd_texture").write(Kd_texture)
            cursor.find_field("Kd_sampler").write(Kd_sampler)
            cursor.find_field("Ks").write(spy.float3(mesh.material['Ks']))
            cursor.find_field("exponent").write(mesh.material['exponent'])

            render_pass.set_render_state(selected_gpu_mesh['render_state'])
            render_pass.draw_indexed(spy.DrawArguments({
                "vertex_count": 3 * selected_gpu_mesh['face_count'],
                "instance_count": 1,
                "start_index_location": 0,
            }))

            if mesh.material['outline_thickness'] > 0:
                root = render_pass.bind_pipeline(outline_pipeline)
                cursor = spy.ShaderCursor(root)

                cursor.find_field("MVP").write(spy.float4x4(MVP))
                cursor.find_field("vertices").write(selected_gpu_mesh['vertices'])
                cursor.find_field("vertex_normals").write(selected_gpu_mesh['vertex_normals'])
                cursor.find_field("thickness").write(mesh.material['outline_thickness'])

                render_pass.set_render_state(selected_gpu_mesh['render_state'])
                render_pass.draw_indexed(spy.DrawArguments({
                    "vertex_count": 3 * selected_gpu_mesh['face_count'],
                    "instance_count": 1,
                    "start_index_location": 0,
                }))

        # Render title card
        root = render_pass.bind_pipeline(title_pipeline)
        cursor = spy.ShaderCursor(root)

        cursor.find_field("title_texture").write(title_texture)
        cursor.find_field("title_sampler").write(Kd_sampler)
        opacity = min(max((t - 10.0) / 2.0, 0.0), 1.0)
        cursor.find_field("opacity").write(opacity)

        render_pass.set_render_state(title_render_state)

        render_pass.draw(spy.DrawArguments({
            "vertex_count": 6,
            "instance_count": 1
        }))

        render_pass.end()

    if args.output is not None and str(args.output).endswith(".mp4"):
        record_animation(
            slang_device,
            color_image,
            render_frame,
            args.output,
            scene.duration,
            30
        )

    elif args.output == None:
        app = window.App(slang_device, color_image)
        vars = {'time': 0.0}
        def update(t, vars):
            vars['time'] = t
            return vars

        def render(command_encoder, vars, img):
            render_frame(command_encoder, vars['time'])

        app.run(vars, render, update)
    else:
        t = args.time % scene.duration if hasattr(args, 'time') else 0.0
        command_encoder = slang_device.create_command_encoder()
        render_frame(command_encoder, t)
        slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        image.save_png(args.output, color_image.to_numpy())
