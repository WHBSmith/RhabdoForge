#version 430 core

layout (location = 0) in vec3 vColor;
layout (location = 0) out vec4 FragColor;

uniform float uAlpha;

void main() {
    FragColor = vec4(vColor, uAlpha);
}
