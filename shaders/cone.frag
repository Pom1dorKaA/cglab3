#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec2 inUV;
layout(location = 2) in vec3 inPosition;

layout(location = 0) out vec4 outColor;

// Lab 3: albedo texture loaded from the filesystem (stb_image) and uploaded
// to VRAM; bound together with the sampler as one image-sampler pair.
layout(binding = 1) uniform sampler2D albedoTexture;

// Shared with the vertex shader; see UniformBufferObject in application.cpp.
layout(binding = 0) uniform UniformBufferObject {
	mat4 model;
	mat4 view;
	mat4 projection;
	vec4 cameraPosition;
	vec4 lightDirection;   // xyz: direction the light travels
	vec4 lightColor;       // rgb: light color, w: intensity
	vec4 ambientColor;     // rgb: ambient color, w: intensity
	vec4 albedo;           // rgb: material albedo
	vec4 specularColor;    // rgb: specular highlight color
	vec4 specularParams;   // x: specular power (shininess)
} ubo;

void main() {
	// World-space normal and view direction for the fragment.
	const vec3 N = normalize(inNormal);
	const vec3 V = normalize(ubo.cameraPosition.xyz - inPosition);

	// Directional light: L points from the surface towards the light.
	const vec3 L = normalize(-ubo.lightDirection.xyz);

	// The albedo now comes from the texture instead of a solid uniform color.
	const vec3 base = texture(albedoTexture, inUV).rgb;
	const vec3 lightRgb = ubo.lightColor.rgb * ubo.lightColor.w;
	const vec3 ambient = ubo.ambientColor.rgb * ubo.ambientColor.w;

	// Lambertian diffuse term.
	const float diffuseFactor = max(dot(N, L), 0.0);
	vec3 color = ambient * base + lightRgb * base * diffuseFactor;

	// Blinn-Phong specular term, masked by the diffuse term.
	const vec3 H = normalize(L + V);
	const float specularFactor = pow(max(dot(N, H), 0.0), ubo.specularParams.x);
	const vec3 specular = ubo.specularColor.rgb * lightRgb * specularFactor;
	color += specular * step(0.001, diffuseFactor);

	outColor = vec4(color, 1.0);
}
