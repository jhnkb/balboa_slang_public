Texture2D title_texture;
SamplerState title_sampler;
float opacity;

struct VertexOutput {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {

    float2 positions[6] = {
        float2(-1,  1),
        float2( 1,  1),
        float2(-1, -1),

        float2( 1,  1),
        float2(-1, -1),
        float2( 1, -1)
    };

    float2 uvs[6] = {
        float2(0, 0),
        float2(1, 0),
        float2(0, 1),

        float2(1, 0),
        float2(0, 1),
        float2(1, 1)
    };

    VertexOutput output;

    float2 pos = positions[vid];
    pos *= 0.4;

    pos.x -= 0.55;
    pos.y += 0.3;

    output.position = float4(pos, 0.0, 1.0);
    output.uv = uvs[vid];

    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {

    float4 color = title_texture.Sample(title_sampler, input.uv);

    color.a *= opacity;

    return color;
}