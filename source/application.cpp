#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

// Third-party library for loading raster images (PNG/JPEG/BMP/...) from disk.
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

// Path to the directory with compiled shaders, provided by CMakeLists.txt.
#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

// Path to the directory with texture assets, provided by CMakeLists.txt.
#ifndef ASSET_DIR
#define ASSET_DIR "assets"
#endif

namespace application {

namespace {

using graphics::internal::context;

// ---------------------------------------------------------------------------
// Minimal column-major 4x4 matrix math (matches the layout of GLSL mat4).
// ---------------------------------------------------------------------------

struct Mat4 {
	float m[16] = {};
};

Mat4 identity() {
	Mat4 result;
	result.m[0] = result.m[5] = result.m[10] = result.m[15] = 1.0f;
	return result;
}

// Returns a * b (columns of b are transformed by a, like in GLSL).
Mat4 multiply(const Mat4& a, const Mat4& b) {
	Mat4 result;
	for (uint32_t column = 0; column < 4; ++column) {
		for (uint32_t row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (uint32_t k = 0; k < 4; ++k) {
				sum += a.m[k * 4 + row] * b.m[column * 4 + k];
			}
			result.m[column * 4 + row] = sum;
		}
	}
	return result;
}

Mat4 translation(float x, float y, float z) {
	Mat4 result = identity();
	result.m[12] = x;
	result.m[13] = y;
	result.m[14] = z;
	return result;
}

Mat4 rotationX(float radians) {
	const float c = std::cos(radians);
	const float s = std::sin(radians);
	Mat4 result = identity();
	result.m[5] = c;
	result.m[6] = s;
	result.m[9] = -s;
	result.m[10] = c;
	return result;
}

Mat4 rotationY(float radians) {
	const float c = std::cos(radians);
	const float s = std::sin(radians);
	Mat4 result = identity();
	result.m[0] = c;
	result.m[2] = -s;
	result.m[8] = s;
	result.m[10] = c;
	return result;
}

Mat4 rotationZ(float radians) {
	const float c = std::cos(radians);
	const float s = std::sin(radians);
	Mat4 result = identity();
	result.m[0] = c;
	result.m[1] = s;
	result.m[4] = -s;
	result.m[5] = c;
	return result;
}

// Right-handed perspective projection, looking down the -Z axis.
Mat4 perspective(float fieldOfViewRadians, float aspect, float nearPlane, float farPlane) {
	const float f = 1.0f / std::tan(fieldOfViewRadians * 0.5f);

	Mat4 result;
	result.m[0] = f / aspect;
	result.m[5] = f;
	result.m[10] = (farPlane + nearPlane) / (nearPlane - farPlane);
	result.m[11] = -1.0f;
	result.m[14] = (2.0f * farPlane * nearPlane) / (nearPlane - farPlane);
	return result;
}

// Right-handed orthographic projection.
Mat4 orthographic(float left, float right, float bottom, float top, float nearPlane,
				  float farPlane) {
	Mat4 result;
	result.m[0] = 2.0f / (right - left);
	result.m[5] = 2.0f / (top - bottom);
	result.m[10] = -2.0f / (farPlane - nearPlane);
	result.m[12] = -(right + left) / (right - left);
	result.m[13] = -(top + bottom) / (top - bottom);
	result.m[14] = -(farPlane + nearPlane) / (farPlane - nearPlane);
	result.m[15] = 1.0f;
	return result;
}

constexpr float degreesToRadians(float degrees) {
	return degrees * 3.14159265358979323846f / 180.0f;
}

// ---------------------------------------------------------------------------
// Cone geometry generation.
// ---------------------------------------------------------------------------

struct Vertex {
	std::array<float, 3> position;
	std::array<float, 3> normal;
	std::array<float, 2> uv; // Lab 3: procedural texture coordinates.
};

void buildCone(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	constexpr uint32_t segments = 48;
	constexpr float radius = 1.0f;
	constexpr float halfHeight = 1.0f;

	// Side normals: for a cone with apex at (0, halfHeight) and base radius
	// `radius`, the outward normal at angle theta is normalize(H*cos, r, H*sin)
	// where H is the full height.
	auto sideNormal = [radius, halfHeight](float theta) {
		const float fullHeight = 2.0f * halfHeight;
		std::array<float, 3> n = {fullHeight * std::cos(theta), radius,
								  fullHeight * std::sin(theta)};
		const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
		n[0] /= length;
		n[1] /= length;
		n[2] /= length;
		return n;
	};

	// Lab 3: texture coordinates are generated procedurally together with
	// positions and normals. Side: u wraps around the cone, v goes from the
	// apex (0) to the base (1). Base: planar projection into the unit square.

	// Vertex 0: apex (smooth side normal, averaged over neighboring faces).
	{
		Vertex apex;
		apex.position = {0.0f, halfHeight, 0.0f};
		// Average of normals of the first and last side segments.
		const std::array<float, 3> n0 = sideNormal(0.0f);
		const std::array<float, 3> n1 =
			sideNormal(2.0f * 3.14159265f * float(segments - 1) / float(segments));
		apex.normal = {
			(n0[0] + n1[0]) * 0.5f,
			(n0[1] + n1[1]) * 0.5f,
			(n0[2] + n1[2]) * 0.5f,
		};
		const float length = std::sqrt(apex.normal[0] * apex.normal[0] +
									   apex.normal[1] * apex.normal[1] +
									   apex.normal[2] * apex.normal[2]);
		apex.normal[0] /= length;
		apex.normal[1] /= length;
		apex.normal[2] /= length;
		apex.uv = {0.5f, 0.0f};
		vertices.push_back(apex);
	}

	// Vertices 1..segments: side base ring (smooth shading, no seam needed).
	for (uint32_t i = 0; i < segments; ++i) {
		const float theta = 2.0f * 3.14159265358979323846f * float(i) / float(segments);
		Vertex vertex;
		vertex.position = {radius * std::cos(theta), -halfHeight, radius * std::sin(theta)};
		vertex.normal = sideNormal(theta);
		vertex.uv = {float(i) / float(segments), 1.0f};
		vertices.push_back(vertex);
	}

	// Vertex segments+1: base center.
	{
		Vertex center;
		center.position = {0.0f, -halfHeight, 0.0f};
		center.normal = {0.0f, -1.0f, 0.0f};
		center.uv = {0.5f, 0.5f};
		vertices.push_back(center);
	}

	// Vertices segments+2..2*segments+1: separate base ring (flat bottom
	// normal, so the normals differ from the side ring).
	for (uint32_t i = 0; i < segments; ++i) {
		const float theta = 2.0f * 3.14159265358979323846f * float(i) / float(segments);
		Vertex vertex;
		vertex.position = {radius * std::cos(theta), -halfHeight, radius * std::sin(theta)};
		vertex.normal = {0.0f, -1.0f, 0.0f};
		// Planar mapping of the base disc into the texture's unit square.
		vertex.uv = {0.5f + 0.5f * std::cos(theta), 0.5f + 0.5f * std::sin(theta)};
		vertices.push_back(vertex);
	}

	// Side triangles: counter-clockwise when seen from outside.
	for (uint32_t i = 0; i < segments; ++i) {
		const uint16_t current = uint16_t(1 + i);
		const uint16_t next = uint16_t(1 + (i + 1) % segments);
		indices.push_back(0);
		indices.push_back(next);
		indices.push_back(current);
	}

	// Base fan: counter-clockwise when seen from below (outside).
	const uint16_t centerIndex = uint16_t(segments + 1);
	for (uint32_t i = 0; i < segments; ++i) {
		const uint16_t current = uint16_t(segments + 2 + i);
		const uint16_t next = uint16_t(segments + 2 + (i + 1) % segments);
		indices.push_back(centerIndex);
		indices.push_back(current);
		indices.push_back(next);
	}
}

// ---------------------------------------------------------------------------
// Application state.
// ---------------------------------------------------------------------------

enum class Projection {
	perspective,
	orthographic,
};

struct Scene {
	Projection projection = Projection::perspective;
	float fieldOfView = 60.0f;	 // degrees
	float orthographicSize = 3.0f; // half-height of the orthographic volume

	float rotationX = 20.0f;	// degrees
	float rotationY = 30.0f;
	float rotationZ = 0.0f;

	float positionX = 0.0f;
	float positionY = 0.0f;
	float positionZ = 0.0f;

	// Lab 2: camera with position, rotation and field of view.
	float cameraPos[3] = {0.0f, 0.0f, 7.0f};
	float cameraYaw = 0.0f;   // degrees around Y
	float cameraPitch = 0.0f; // degrees around X

	// Lab 2: single directional light (Blinn-Phong).
	float lightDir[3] = {-0.4f, -1.0f, -0.6f}; // direction the light travels
	float lightColor[3] = {1.0f, 1.0f, 1.0f};
	float lightIntensity = 1.0f;

	// Lab 2: material parameters of the Blinn-Phong model.
	float albedo[3] = {1.0f, 1.0f, 1.0f};
	float specularColor[3] = {1.0f, 1.0f, 1.0f};
	float specularPower = 32.0f;

	// Lab 2: ambient light.
	float ambientColor[3] = {0.15f, 0.15f, 0.18f};
	float ambientIntensity = 1.0f;

	bool autoRotate = true;
	float autoRotateSpeed = 40.0f; // degrees per second

	bool showDemoWindow = false;

	double lastTime = 0.0;
};

// Uniform buffer layout, must match the shader (std140: vec4 members).
struct UniformBufferObject {
	Mat4 model;
	Mat4 view;
	Mat4 projection;
	float cameraPosition[4];	// xyz
	float lightDirection[4];	// xyz
	float lightColor[4];		// rgb + intensity
	float ambientColor[4];		// rgb + intensity
	float albedo[4];			// rgb
	float specularColor[4];		// rgb
	float specularParams[4];	// x = specular power
};

struct VertexBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
};

Scene scene;

VertexBuffer vertexBuffer;
VertexBuffer indexBuffer;

VkBuffer uniformBuffer = VK_NULL_HANDLE;
VmaAllocation uniformAllocation = VK_NULL_HANDLE;
UniformBufferObject* uniformMapped = nullptr;

// Lab 3: albedo texture, loaded from a file and stored in VRAM.
VkImage textureImage = VK_NULL_HANDLE;
VmaAllocation textureAllocation = VK_NULL_HANDLE;
VkImageView textureView = VK_NULL_HANDLE;
VkSampler textureSampler = VK_NULL_HANDLE;
uint32_t textureWidth = 0;
uint32_t textureHeight = 0;

VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkShaderModule vertexShader = VK_NULL_HANDLE;
VkShaderModule fragmentShader = VK_NULL_HANDLE;

VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet descriptorSet = VK_NULL_HANDLE;

std::vector<Vertex> coneVertices;
std::vector<uint16_t> coneIndices;

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

std::vector<char> readFile(const std::string& path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return {};
	}

	const std::streampos size = file.tellg();
	if (size <= 0) {
		std::cerr << "Shader file is empty: " << path << '\n';
		return {};
	}

	const size_t byteCount = size_t(size);
	std::vector<char> data(byteCount);
	file.seekg(0);
	file.read(data.data(), size);
	return data;
}

VkShaderModule createShaderModule(const std::string& path) {
	const std::vector<char> code = readFile(path);
	if (code.empty()) {
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo create = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};

	VkShaderModule result = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &create, nullptr, &result) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shader module from " << path << '\n';
		return VK_NULL_HANDLE;
	}

	return result;
}

// Lab 3: the vertex/index data is placed in VRAM (device-local memory).
// The CPU writes it into a temporary staging buffer, then the GPU copies it
// into the final buffer with a one-shot command buffer (vkCmdCopyBuffer).
bool uploadBufferToGpu(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
					   VertexBuffer& result) {
	auto& ctx = context;

	// Final buffer: device-local (VRAM). It is the destination of the
	// staging copy, so it must also carry VK_BUFFER_USAGE_TRANSFER_DST_BIT.
	{
		const VkBufferCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size,
			.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};

		const VmaAllocationCreateInfo allocation = {
			.usage = VMA_MEMORY_USAGE_GPU_ONLY,
		};

		if (vmaCreateBuffer(ctx.allocator, &create, &allocation, &result.buffer,
							&result.allocation, nullptr) != VK_SUCCESS) {
			std::cerr << "Failed to create device-local Vulkan buffer of " << size
					  << " bytes\n";
			return false;
		}
	}

	// Staging buffer: host-visible, write-combined is fine for a one-time
	// upload; the mapped pointer lets us memcpy the data directly.
	VkBuffer stagingBuffer = VK_NULL_HANDLE;
	VmaAllocation stagingAllocation = VK_NULL_HANDLE;
	{
		const VkBufferCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size,
			.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};

		const VmaAllocationCreateInfo allocation = {
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
					 VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO,
		};

		if (vmaCreateBuffer(ctx.allocator, &create, &allocation, &stagingBuffer,
							&stagingAllocation, nullptr) != VK_SUCCESS) {
			std::cerr << "Failed to create staging Vulkan buffer\n";
			return false;
		}

		void* mapped = nullptr;
		vmaMapMemory(ctx.allocator, stagingAllocation, &mapped);
		std::memcpy(mapped, data, size_t(size));
		vmaUnmapMemory(ctx.allocator, stagingAllocation);
	}

	// One-time copy command buffer.
	VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
	{
		const VkCommandBufferAllocateInfo allocate = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = context.upload_command_pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};

		if (vkAllocateCommandBuffers(ctx.device, &allocate, &commandBuffer) !=
			VK_SUCCESS) {
			std::cerr << "Failed to allocate Vulkan command buffer\n";
			return false;
		}

		const VkCommandBufferBeginInfo begin = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};

		if (vkBeginCommandBuffer(commandBuffer, &begin) != VK_SUCCESS) {
			std::cerr << "Failed to begin Vulkan command buffer\n";
			return false;
		}

		const VkBufferCopy region = {
			.srcOffset = 0,
			.dstOffset = 0,
			.size = size,
		};
		vkCmdCopyBuffer(commandBuffer, stagingBuffer, result.buffer, 1, &region);

		if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
			std::cerr << "Failed to end Vulkan command buffer\n";
			return false;
		}
	}

	{
		const VkSubmitInfo submit = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &commandBuffer,
		};

		if (vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE) !=
			VK_SUCCESS) {
			std::cerr << "Failed to submit Vulkan copy command\n";
			return false;
		}
		vkQueueWaitIdle(ctx.graphics_queue);
	}

	vkFreeCommandBuffers(ctx.device, context.upload_command_pool, 1, &commandBuffer);
	vmaDestroyBuffer(ctx.allocator, stagingBuffer, stagingAllocation);

	return true;
}

// Lab 3: loads a raster image from the filesystem with stb_image, creates a
// Vulkan image in VRAM and copies the pixels into it via a staging buffer.
bool loadTextureFromDisk(const std::string& path) {
	auto& ctx = context;

	int width = 0;
	int height = 0;
	int channels = 0;
	unsigned char* pixels =
		stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha);
	if (pixels == nullptr) {
		std::cerr << "Failed to load texture " << path << ": " << stbi_failure_reason()
				  << '\n';
		return false;
	}

	textureWidth = uint32_t(width);
	textureHeight = uint32_t(height);

	// Image in VRAM: sampled by the fragment shader, filled by the copy.
	{
		const VkImageCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = VK_FORMAT_R8G8B8A8_UNORM,
			.extent = {uint32_t(width), uint32_t(height), 1},
			.mipLevels = 1,
			.arrayLayers = 1,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_OPTIMAL,
			.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		};

		const VmaAllocationCreateInfo allocation = {
			.usage = VMA_MEMORY_USAGE_AUTO,
		};

		if (vmaCreateImage(ctx.allocator, &create, &allocation, &textureImage,
						   &textureAllocation, nullptr) != VK_SUCCESS) {
			stbi_image_free(pixels);
			std::cerr << "Failed to create Vulkan texture image\n";
			return false;
		}
	}

	// Staging buffer with the raw pixels.
	VkBuffer stagingBuffer = VK_NULL_HANDLE;
	VmaAllocation stagingAllocation = VK_NULL_HANDLE;
	{
		const VkDeviceSize size = VkDeviceSize(width) * VkDeviceSize(height) * 4;

		const VkBufferCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = size,
			.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};

		const VmaAllocationCreateInfo allocation = {
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
					 VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO,
		};

		if (vmaCreateBuffer(ctx.allocator, &create, &allocation, &stagingBuffer,
							&stagingAllocation, nullptr) != VK_SUCCESS) {
			stbi_image_free(pixels);
			std::cerr << "Failed to create texture staging buffer\n";
			return false;
		}

		void* mapped = nullptr;
		vmaMapMemory(ctx.allocator, stagingAllocation, &mapped);
		std::memcpy(mapped, pixels, size_t(size));
		vmaUnmapMemory(ctx.allocator, stagingAllocation);
	}
	stbi_image_free(pixels);

	// One-time command buffer: UNDEFINED -> TRANSFER_DST_OPTIMAL, copy,
	// then TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL.
	{
		const VkCommandBufferAllocateInfo allocate = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = context.upload_command_pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1,
		};

		VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
		if (vkAllocateCommandBuffers(ctx.device, &allocate, &commandBuffer) !=
			VK_SUCCESS) {
			std::cerr << "Failed to allocate Vulkan command buffer\n";
			return false;
		}

		const VkCommandBufferBeginInfo begin = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
		};

		if (vkBeginCommandBuffer(commandBuffer, &begin) != VK_SUCCESS) {
			std::cerr << "Failed to begin Vulkan command buffer\n";
			return false;
		}

		const VkImageMemoryBarrier toTransferDst = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = 0,
			.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = textureImage,
			.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			},
		};
		vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
							 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
							 &toTransferDst);

		const VkBufferImageCopy region = {
			.bufferOffset = 0,
			.bufferRowLength = 0,
			.bufferImageHeight = 0,
			.imageSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = 0,
				.baseArrayLayer = 0,
				.layerCount = 1,
			},
			.imageOffset = {0, 0, 0},
			.imageExtent = {uint32_t(width), uint32_t(height), 1},
		};
		vkCmdCopyBufferToImage(commandBuffer, stagingBuffer, textureImage,
							   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

		const VkImageMemoryBarrier toShaderRead = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = textureImage,
			.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			},
		};
		vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
							 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
							 nullptr, 1, &toShaderRead);

		if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
			std::cerr << "Failed to end Vulkan command buffer\n";
			return false;
		}

		const VkSubmitInfo submit = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &commandBuffer,
		};

		if (vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE) !=
			VK_SUCCESS) {
			std::cerr << "Failed to submit Vulkan texture upload\n";
			return false;
		}
		vkQueueWaitIdle(ctx.graphics_queue);
		vkFreeCommandBuffers(ctx.device, context.upload_command_pool, 1, &commandBuffer);
	}

	vmaDestroyBuffer(ctx.allocator, stagingBuffer, stagingAllocation);

	// Image view for sampling.
	{
		const VkImageViewCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image = textureImage,
			.viewType = VK_IMAGE_VIEW_TYPE_2D,
			.format = VK_FORMAT_R8G8B8A8_UNORM,
			.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			},
		};

		if (vkCreateImageView(ctx.device, &create, nullptr, &textureView) !=
			VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan image view\n";
			return false;
		}
	}

	// Linear filtering with repeating addressing so the cone's side UV seam
	// and the base wrap around nicely.
	{
		const VkSamplerCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = VK_FILTER_LINEAR,
			.minFilter = VK_FILTER_LINEAR,
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
			.mipLodBias = 0.0f,
			.anisotropyEnable = VK_FALSE,
			.maxAnisotropy = 1.0f,
			.compareEnable = VK_FALSE,
			.minLod = 0.0f,
			.maxLod = 0.0f,
		};

		if (vkCreateSampler(ctx.device, &create, nullptr, &textureSampler) !=
			VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan sampler\n";
			return false;
		}
	}

	return true;
}

bool createDescriptorSet() {
	const VkDescriptorPoolSize poolSizes[] = {
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
		},
	};

	const VkDescriptorPoolCreateInfo pool = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 2,
		.pPoolSizes = poolSizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool, nullptr, &descriptorPool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptorPool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptorSetLayout,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate, &descriptorSet) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo bufferInfo = {
		.buffer = uniformBuffer,
		.offset = 0,
		.range = sizeof(UniformBufferObject),
	};

	const VkDescriptorImageInfo imageInfo = {
		.sampler = textureSampler,
		.imageView = textureView,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};

	// The offset inside the uniform buffer is passed at draw time through
	// pDynamicOffsets of vkCmdBindDescriptorSets (dynamic UBO).
	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptorSet,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &bufferInfo,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptorSet,
			.dstBinding = 1,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &imageInfo,
		},
	};

	vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);

	return true;
}

bool createGraphicsPipeline() {
	vertexShader = createShaderModule(std::string(SHADER_DIR) + "/cone.vert.spv");
	fragmentShader = createShaderModule(std::string(SHADER_DIR) + "/cone.frag.spv");
	if (vertexShader == VK_NULL_HANDLE || fragmentShader == VK_NULL_HANDLE) {
		return false;
	}

	// Descriptor set layout: binding 0 is a dynamic uniform buffer with the
	// matrices, binding 1 is the single image-sampler pair with the texture
	// (one descriptor set for the whole scene, no push constants).
	{
		const VkDescriptorSetLayoutBinding bindings[] = {
			{
				.binding = 0,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.descriptorCount = 1,
				.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
			},
			{
				.binding = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.descriptorCount = 1,
				.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
			},
		};

		const VkDescriptorSetLayoutCreateInfo layout = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = 2,
			.pBindings = bindings,
		};

		if (vkCreateDescriptorSetLayout(context.device, &layout, nullptr,
										&descriptorSetLayout) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan descriptor set layout\n";
			return false;
		}
	}

	{
		const VkPipelineLayoutCreateInfo layout = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &descriptorSetLayout,
		};

		if (vkCreatePipelineLayout(context.device, &layout, nullptr, &pipelineLayout) !=
		   VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan pipeline layout\n";
			return false;
		}
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertexShader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragmentShader,
			.pName = "main",
		},
	};

	// Vertex input: position, normal and texture coordinates, interleaved
	// in one buffer.
	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertexInput = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo inputAssembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE,
	};

	// The viewport and the scissor are dynamic: their size changes with the
	// window, and we do not want to recreate the pipeline on every resize.
	const VkDynamicState dynamicStates[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamicState = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamicStates,
	};

	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE,
	};

	const VkPipelineDepthStencilStateCreateInfo depthStencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
		.depthBoundsTestEnable = VK_FALSE,
		.stencilTestEnable = VK_FALSE,
	};

	const VkPipelineColorBlendAttachmentState blendAttachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
						  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo colorBlending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable = VK_FALSE,
		.attachmentCount = 1,
		.pAttachments = &blendAttachment,
	};

	const VkGraphicsPipelineCreateInfo create = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertexInput,
		.pInputAssemblyState = &inputAssembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depthStencil,
		.pColorBlendState = &colorBlending,
		.pDynamicState = &dynamicState,
		.layout = pipelineLayout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &create, nullptr,
								  &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

void destroyPipelineResources() {
	if (pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	if (pipelineLayout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
		pipelineLayout = VK_NULL_HANDLE;
	}
	if (descriptorSetLayout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);
		descriptorSetLayout = VK_NULL_HANDLE;
	}
	if (vertexShader != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertexShader, nullptr);
		vertexShader = VK_NULL_HANDLE;
	}
	if (fragmentShader != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, fragmentShader, nullptr);
		fragmentShader = VK_NULL_HANDLE;
	}
}

void updateMatrices() {
	// Model: rotate the cone around its own center, then move it.
	Mat4 model = translation(scene.positionX, scene.positionY, scene.positionZ);
	model = multiply(model, rotationZ(degreesToRadians(scene.rotationZ)));
	model = multiply(model, rotationY(degreesToRadians(scene.rotationY)));
	model = multiply(model, rotationX(degreesToRadians(scene.rotationX)));

	// View: camera at scene.cameraPos looking down -Z after yaw/pitch rotation.
	const Mat4 view = multiply(
		multiply(rotationX(degreesToRadians(scene.cameraPitch)),
				 rotationY(degreesToRadians(scene.cameraYaw))),
		translation(-scene.cameraPos[0], -scene.cameraPos[1], -scene.cameraPos[2]));

	// Projection: chosen dynamically in the UI.
	const float aspect =
		float(context.swapchain_extent.width) / float(context.swapchain_extent.height);

	Mat4 projection;
	if (scene.projection == Projection::perspective) {
		projection = perspective(degreesToRadians(scene.fieldOfView), aspect, 0.1f, 100.0f);
	} else {
		const float halfHeight = scene.orthographicSize;
		const float halfWidth = halfHeight * aspect;
		// Symmetric depth range keeps the cone (z ~ -7 in view space) well
		// inside the clip volume for either near/far sign convention.
		projection = orthographic(-halfWidth, halfWidth, -halfHeight, halfHeight,
								  -100.0f, 100.0f);
	}

	uniformMapped->model = model;
	uniformMapped->view = view;
	uniformMapped->projection = projection;

	for (int i = 0; i < 3; ++i) {
		uniformMapped->cameraPosition[i] = scene.cameraPos[i];
		uniformMapped->lightDirection[i] = scene.lightDir[i];
		uniformMapped->lightColor[i] = scene.lightColor[i];
		uniformMapped->ambientColor[i] = scene.ambientColor[i];
		uniformMapped->albedo[i] = scene.albedo[i];
		uniformMapped->specularColor[i] = scene.specularColor[i];
	}
	uniformMapped->cameraPosition[3] = 0.0f;
	uniformMapped->lightDirection[3] = 0.0f;
	uniformMapped->lightColor[3] = scene.lightIntensity;
	uniformMapped->ambientColor[3] = scene.ambientIntensity;
	uniformMapped->albedo[3] = 0.0f;
	uniformMapped->specularColor[3] = 0.0f;
	uniformMapped->specularParams[0] = scene.specularPower;
	uniformMapped->specularParams[1] = 0.0f;
	uniformMapped->specularParams[2] = 0.0f;
	uniformMapped->specularParams[3] = 0.0f;
}

} // namespace

bool initialize() {
	if (!createGraphicsPipeline()) {
		destroyPipelineResources();
		return false;
	}

	// Lab 3: vertex and index data is generated on the CPU, written into a
	// staging buffer and copied by the GPU into device-local VRAM buffers.
	buildCone(coneVertices, coneIndices);

	if (!uploadBufferToGpu(coneVertices.data(),
						   VkDeviceSize(coneVertices.size() * sizeof(Vertex)),
						   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertexBuffer)) {
		destroyPipelineResources();
		return false;
	}

	if (!uploadBufferToGpu(coneIndices.data(),
						   VkDeviceSize(coneIndices.size() * sizeof(uint16_t)),
						   VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indexBuffer)) {
		destroyPipelineResources();
		return false;
	}

	// Lab 3: albedo texture loaded from the filesystem with stb_image and
	// uploaded to VRAM; bound as one image-sampler pair in the descriptor set.
	if (!loadTextureFromDisk(std::string(ASSET_DIR) + "/cone.png")) {
		destroyPipelineResources();
		return false;
	}

	// Uniform buffer with the model/view/projection matrices. The buffer is
	// bound as a dynamic UBO: the offset is passed at draw time. Dynamic-ness
	// is expressed by the descriptor type and pDynamicOffsets; the buffer
	// usage stays UNIFORM_BUFFER_BIT.
	{
		const VkBufferCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = sizeof(UniformBufferObject),
			.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};

		const VmaAllocationCreateInfo allocation = {
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
					 VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO,
		};

		if (vmaCreateBuffer(context.allocator, &create, &allocation, &uniformBuffer,
							&uniformAllocation, nullptr) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan uniform buffer\n";
			destroyPipelineResources();
			return false;
		}

		vmaMapMemory(context.allocator, uniformAllocation,
					 reinterpret_cast<void**>(&uniformMapped));
	}

	if (!createDescriptorSet()) {
		destroyPipelineResources();
		return false;
	}

	updateMatrices();
	scene.lastTime = 0.0;

	return true;
}

void shutdown() {
	auto& ctx = context;

	vkQueueWaitIdle(ctx.graphics_queue);

	if (descriptorPool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
		descriptorPool = VK_NULL_HANDLE;
	}
	descriptorSet = VK_NULL_HANDLE;

	if (uniformBuffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(ctx.allocator, uniformBuffer, uniformAllocation);
		uniformBuffer = VK_NULL_HANDLE;
		uniformAllocation = VK_NULL_HANDLE;
		uniformMapped = nullptr;
	}

	if (vertexBuffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(ctx.allocator, vertexBuffer.buffer, vertexBuffer.allocation);
		vertexBuffer = {};
	}
	if (indexBuffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(ctx.allocator, indexBuffer.buffer, indexBuffer.allocation);
		indexBuffer = {};
	}

	// Lab 3: destroy the texture resources.
	if (textureSampler != VK_NULL_HANDLE) {
		vkDestroySampler(ctx.device, textureSampler, nullptr);
		textureSampler = VK_NULL_HANDLE;
	}
	if (textureView != VK_NULL_HANDLE) {
		vkDestroyImageView(ctx.device, textureView, nullptr);
		textureView = VK_NULL_HANDLE;
	}
	if (textureImage != VK_NULL_HANDLE) {
		vmaDestroyImage(ctx.allocator, textureImage, textureAllocation);
		textureImage = VK_NULL_HANDLE;
		textureAllocation = VK_NULL_HANDLE;
	}

	destroyPipelineResources();
}

void update(double time) {
	const double deltaTime = scene.lastTime == 0.0 ? 0.0 : time - scene.lastTime;
	scene.lastTime = time;

	if (scene.autoRotate) {
		scene.rotationY = std::fmod(scene.rotationY + scene.autoRotateSpeed * float(deltaTime),
									360.0f);
	}

	updateMatrices();

	ImGui::SetNextWindowSize(ImVec2(360, 0), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Lab 3: Texture Mapping")) {
		if (ImGui::BeginCombo("Projection",
							  scene.projection == Projection::perspective ? "Perspective"
																		   : "Orthographic")) {
			if (ImGui::Selectable("Perspective", scene.projection == Projection::perspective)) {
				scene.projection = Projection::perspective;
			}
			if (ImGui::Selectable("Orthographic", scene.projection == Projection::orthographic)) {
				scene.projection = Projection::orthographic;
			}
			ImGui::EndCombo();
		}

		if (scene.projection == Projection::orthographic) {
			ImGui::SliderFloat("Ortho size", &scene.orthographicSize, 1.0f, 10.0f, "%.1f");
		}

		ImGui::SeparatorText("Camera");
		ImGui::SliderFloat3("Position", scene.cameraPos, -20.0f, 20.0f);
		ImGui::SliderFloat("Yaw", &scene.cameraYaw, -180.0f, 180.0f, "%.0f deg");
		ImGui::SliderFloat("Pitch", &scene.cameraPitch, -89.0f, 89.0f, "%.0f deg");
		ImGui::SliderFloat("Field of view", &scene.fieldOfView, 20.0f, 140.0f, "%.0f deg");

		ImGui::SeparatorText("Directional light");
		ImGui::SliderFloat3("Direction", scene.lightDir, -1.0f, 1.0f);
		ImGui::ColorEdit3("Color##light", scene.lightColor);
		ImGui::SliderFloat("Intensity##light", &scene.lightIntensity, 0.0f, 5.0f);

		ImGui::SeparatorText("Material (Blinn-Phong)");
		// Lab 3: the albedo comes from the texture, not from a solid color.
		ImGui::Text("Albedo: texture (cone.png, %u x %u)", textureWidth, textureHeight);
		ImGui::ColorEdit3("Specular color", scene.specularColor);
		ImGui::SliderFloat("Specular power", &scene.specularPower, 1.0f, 256.0f, "%.0f");

		ImGui::SeparatorText("Ambient light");
		ImGui::ColorEdit3("Color##ambient", scene.ambientColor);
		ImGui::SliderFloat("Intensity##ambient", &scene.ambientIntensity, 0.0f, 2.0f);

		ImGui::SeparatorText("Transformation");

		ImGui::SliderFloat("Rotation X", &scene.rotationX, 0.0f, 360.0f, "%.0f deg");
		ImGui::SliderFloat("Rotation Y", &scene.rotationY, 0.0f, 360.0f, "%.0f deg");
		ImGui::SliderFloat("Rotation Z", &scene.rotationZ, 0.0f, 360.0f, "%.0f deg");

		ImGui::SliderFloat("Position X", &scene.positionX, -4.0f, 4.0f);
		ImGui::SliderFloat("Position Y", &scene.positionY, -4.0f, 4.0f);
		ImGui::SliderFloat("Position Z", &scene.positionZ, -4.0f, 4.0f);

		ImGui::Checkbox("Auto rotation", &scene.autoRotate);
		if (scene.autoRotate) {
			ImGui::SliderFloat("Speed", &scene.autoRotateSpeed, 0.0f, 360.0f, "%.0f deg/s");
		}

		ImGui::SeparatorText("Info");
		ImGui::Text("Vertices: %zu", coneVertices.size());
		ImGui::Text("Indices: %zu", coneIndices.size());
		ImGui::Text("Window: %u x %u", context.swapchain_extent.width,
					context.swapchain_extent.height);

		ImGui::Checkbox("ImGui demo window", &scene.showDemoWindow);
	}
	ImGui::End();

	if (scene.showDemoWindow) {
		ImGui::ShowDemoWindow();
	}
}

void render(const graphics::internal::FrameData& fd) {
	auto& ctx = context;

	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	if (vkBeginCommandBuffer(fd.command_buffer, &begin) != VK_SUCCESS) {
		std::cerr << "Failed to begin Vulkan command buffer\n";
		return;
	}

	const VkClearValue clearValues[] = {
		{.color = {0.05f, 0.06f, 0.09f, 1.0f}},
		{.depthStencil = {1.0f, 0}},
	};

	const VkRenderPassBeginInfo renderPassBegin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = ctx.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {{0, 0}, ctx.swapchain_extent},
		.clearValueCount = 2,
		.pClearValues = clearValues,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &renderPassBegin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	// The viewport follows the swapchain size (dynamic state).
	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(ctx.swapchain_extent.width),
		.height = float(ctx.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

	const VkRect2D scissor = {{0, 0}, ctx.swapchain_extent};
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	// Dynamic UBO: the offset of the uniform data inside the buffer is
	// specified here, at draw time (lab 3 requirement).
	const uint32_t dynamicOffsets[] = {0};
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
							0, 1, &descriptorSet, 1, dynamicOffsets);

	const VkBuffer vertexBuffers[] = {vertexBuffer.buffer};
	const VkDeviceSize offsets[] = {0};
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);

	vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);

	vkCmdDrawIndexed(fd.command_buffer, uint32_t(coneIndices.size()), 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);

	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to end Vulkan command buffer\n";
	}
}

} // namespace application