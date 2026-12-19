#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec3 outNormal;
layout(location = 1) out vec2 outUV;
layout(location = 2) out vec3 outPosition;

// Must match the C++ UniformBufferObject (std140).
layout(binding = 0) uniform UniformBufferObject {
	mat4 model;
	mat4 view;
	mat4 projection;
	vec4 cameraPosition;	// xyz
	vec4 lightDirection;	// xyz, direction the light travels
	vec4 lightColor;		// rgb + intensity
	vec4 ambientColor;		// rgb + intensity
	vec4 albedo;			// rgb
	vec4 specularColor;		// rgb
	vec4 specularParams;	// x = specular power
} ubo;

void main() {
	gl_Position = ubo.projection * ubo.view * ubo.model * vec4(inPosition, 1.0);
	outNormal = mat3(ubo.model) * inNormal;
	outUV = inUV;
	outPosition = (ubo.model * vec4(inPosition, 1.0)).xyz;
}