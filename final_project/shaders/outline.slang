// retrieve original vertex position
// retrieve and normalize its vertex normal
// move the vertex outward by some thickness
// convert the expanded position into a float4 with w = 1.0
// multiply it by MVP

// --- P' = P + (t * N) --- //

StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;

uniform float4x4 MVP;

[shader("vertex")]
float4 vertex_main(uint vid : SV_VertexID) : SV_Position {
    float thickness = 4.0;

    float3 p = vertices[vid];
    float3 vertex_normal = vertex_normals[vid];
    float3 N = vertex_normal/length(vertex_normal);

    float3 expanded_vertex = p + (thickness * N);

    float4 expanded_position = float4(expanded_vertex, 1.0);

    return mul(MVP, expanded_position);
}

[shader("fragment")]
float4 fragment_main() : SV_Target {

    float4 black = float4(0.0,0.0,0.0,1.0);
    return black;

}