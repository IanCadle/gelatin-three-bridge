// Clean MIT ShaderChunk, ShaderLib, UniformsLib & UniformsUtils used by the AOT GLSL -> WGSL compiler.
class Color { constructor(hex = 0xffffff) { this.r = ((hex >> 16) & 255) / 255; this.g = ((hex >> 8) & 255) / 255; this.b = (hex & 255) / 255; } clone() { return Object.assign(new Color(), this); } }
class Vector2 { constructor(x = 0, y = 0) { this.x = x; this.y = y; } clone() { return new Vector2(this.x, this.y); } }
class Vector3 { constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; } clone() { return new Vector3(this.x, this.y, this.z); } }
class Matrix3 { constructor() { this.elements = [1, 0, 0, 0, 1, 0, 0, 0, 1]; } clone() { const m = new Matrix3(); m.elements = this.elements.slice(); return m; } }

export const ShaderChunk = {
  common: /* glsl */ `
#define PI 3.141592653589793
#define PI2 6.283185307179586
#define RECIPROCAL_PI 0.3183098861837907
#define EPSILON 1e-6
#ifndef saturate
#define saturate( a ) clamp( a, 0.0, 1.0 )
#endif
struct IncidentLight { vec3 color; vec3 direction; bool visible; };
struct ReflectedLight { vec3 directDiffuse; vec3 directSpecular; vec3 indirectDiffuse; vec3 indirectSpecular; };
struct GeometricContext { vec3 position; vec3 normal; vec3 viewDir; };
vec4 sRGBTransferOETF( vec4 value ) {
  vec3 c = max( value.rgb, vec3( 0.0 ) );
  return vec4( mix( pow( c, vec3( 0.41666 ) ) * 1.055 - vec3( 0.055 ), c * 12.92, vec3( lessThanEqual( c, vec3( 0.0031308 ) ) ) ), value.a );
}
`,
  uv_pars_vertex: `#ifdef USE_UV\nvarying vec2 vUv;\n#endif`,
  uv_vertex: `#ifdef USE_UV\nvUv = uv;\n#endif`,
  uv_pars_fragment: `#ifdef USE_UV
varying vec2 vUv;
#define vMapUv vUv
#define vAlphaMapUv vUv
#define vNormalMapUv vUv
#define vAoMapUv vUv
#define vRoughnessMapUv vUv
#define vMetalnessMapUv vUv
#define vEmissiveMapUv vUv
#endif`,
  uv_fragment: ``,
  color_pars_vertex: `#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA ) || defined( USE_INSTANCING_COLOR )\nvarying vec4 vColor;\n#endif`,
  color_vertex: `#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA ) || defined( USE_INSTANCING_COLOR )\nvColor = vec4( 1.0 );\n#endif\n#ifdef USE_COLOR\nvColor.rgb *= color.rgb;\n#endif\n#ifdef USE_INSTANCING_COLOR\nvColor.rgb *= instanceColor.rgb;\n#endif`,
  color_pars_fragment: `#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA ) || defined( USE_INSTANCING_COLOR )\nvarying vec4 vColor;\n#endif`,
  color_fragment: `#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA ) || defined( USE_INSTANCING_COLOR )\ndiffuseColor *= vColor;\n#endif`,
  beginnormal_vertex: `vec3 objectNormal = vec3( normal );`,
  morphnormal_vertex: ``,
  morphtarget_pars_vertex: ``,
  skinning_pars_vertex: `#ifdef USE_SKINNING
uniform mat4 bindMatrix;
uniform mat4 bindMatrixInverse;
uniform highp sampler2D boneTexture;
attribute vec4 skinIndex;
attribute vec4 skinWeight;
mat4 getBoneMatrix( float i ) {
  int size = textureSize( boneTexture, 0 ).x;
  int j = int( i ) * 4;
  int x = j % size;
  int y = j / size;
  vec4 v1 = texelFetch( boneTexture, ivec2( x, y ), 0 );
  vec4 v2 = texelFetch( boneTexture, ivec2( x + 1, y ), 0 );
  vec4 v3 = texelFetch( boneTexture, ivec2( x + 2, y ), 0 );
  vec4 v4 = texelFetch( boneTexture, ivec2( x + 3, y ), 0 );
  return mat4( v1, v2, v3, v4 );
}
#endif`,
  skinbase_vertex: `#ifdef USE_SKINNING
mat4 boneMatX = getBoneMatrix( skinIndex.x );
mat4 boneMatY = getBoneMatrix( skinIndex.y );
mat4 boneMatZ = getBoneMatrix( skinIndex.z );
mat4 boneMatW = getBoneMatrix( skinIndex.w );
#endif`,
  skinnormal_vertex: `#ifdef USE_SKINNING
mat4 skinMatrix = mat4( 0.0 );
skinMatrix += skinWeight.x * boneMatX;
skinMatrix += skinWeight.y * boneMatY;
skinMatrix += skinWeight.z * boneMatZ;
skinMatrix += skinWeight.w * boneMatW;
skinMatrix = bindMatrixInverse * skinMatrix * bindMatrix;
objectNormal = vec4( skinMatrix * vec4( objectNormal, 0.0 ) ).xyz;
#endif`,
  defaultnormal_vertex: `vec3 transformedNormal = objectNormal;\n#ifdef USE_INSTANCING\nmat3 im = mat3( instanceMatrix );\ntransformedNormal /= vec3( dot( im[0], im[0] ), dot( im[1], im[1] ), dot( im[2], im[2] ) );\ntransformedNormal = im * transformedNormal;\n#endif\ntransformedNormal = normalMatrix * transformedNormal;`,
  normal_vertex: `vNormal = normalize( transformedNormal );`,
  begin_vertex: `vec3 transformed = vec3( position );`,
  morphtarget_vertex: ``,
  skinning_vertex: `#ifdef USE_SKINNING
vec4 skinVertex = bindMatrix * vec4( transformed, 1.0 );
vec4 skinned = vec4( 0.0 );
skinned += boneMatX * skinVertex * skinWeight.x;
skinned += boneMatY * skinVertex * skinWeight.y;
skinned += boneMatZ * skinVertex * skinWeight.z;
skinned += boneMatW * skinVertex * skinWeight.w;
transformed = ( bindMatrixInverse * skinned ).xyz;
#endif`,
  project_vertex: `vec4 mvPosition = vec4( transformed, 1.0 );\n#ifdef USE_INSTANCING\nmvPosition = instanceMatrix * mvPosition;\n#endif\nmvPosition = modelViewMatrix * mvPosition;\ngl_Position = projectionMatrix * mvPosition;`,
  worldpos_vertex: `vec4 worldPosition = vec4( transformed, 1.0 );\n#ifdef USE_INSTANCING\nworldPosition = instanceMatrix * worldPosition;\n#endif\nworldPosition = modelMatrix * worldPosition;`,
  clipping_planes_pars_vertex: ``,
  clipping_planes_vertex: ``,
  clipping_planes_pars_fragment: ``,
  clipping_planes_fragment: ``,
  logdepthbuf_pars_vertex: ``,
  logdepthbuf_vertex: ``,
  logdepthbuf_pars_fragment: ``,
  logdepthbuf_fragment: ``,
  shadowmap_pars_vertex: `#ifdef USE_SHADOWMAP
uniform mat4 uG4ShadowMatrix0;
uniform mat4 uG4ShadowMatrix1;
uniform vec4 uG4ShadowParams;
varying vec4 vG4ShadowCoord0;
varying vec4 vG4ShadowCoord1;
varying float vG4ViewDepth;
#endif`,
  shadowmap_vertex: `#ifdef USE_SHADOWMAP
vec3 g4ShWorldPos = worldPosition.xyz;
#ifdef USE_SHADOW_NORMAL_BIAS
vec3 g4ShNrm = objectNormal;
#ifdef USE_INSTANCING
g4ShNrm = mat3( instanceMatrix ) * g4ShNrm;
#endif
vec3 g4ShWorldNrm = mat3( modelMatrix ) * g4ShNrm;
float g4ShNrmLen = length( g4ShWorldNrm );
if ( g4ShNrmLen > 1e-6 ) {
  g4ShWorldPos += ( g4ShWorldNrm / g4ShNrmLen ) * max( -uG4ShadowParams.z, 0.0 );
}
#endif
vG4ShadowCoord0 = uG4ShadowMatrix0 * vec4( g4ShWorldPos, 1.0 );
vG4ShadowCoord1 = uG4ShadowMatrix1 * vec4( g4ShWorldPos, 1.0 );
vG4ViewDepth = -mvPosition.z;
#endif`,
  shadowmap_pars_fragment: `#ifdef USE_SHADOWMAP
uniform sampler2DShadow uG4ShadowMap0;
uniform sampler2DShadow uG4ShadowMap1;
uniform vec4 uG4ShadowParams;
varying vec4 vG4ShadowCoord0;
varying vec4 vG4ShadowCoord1;
varying float vG4ViewDepth;
float g4EvalShadowCoord( vec4 sc ) {
  float texel = 1.0 / max( uG4ShadowParams.x, 256.0 );
  if ( uG4ShadowParams.z < 0.0 ) {
    // Three.js single biased shadow matrix ([0..1] XY OpenGL-flipped RT, [0..1] Z)
    vec3 sp = sc.xyz / max( sc.w, 1e-6 );
    float inB = step( 0.001, sp.x ) * step( sp.x, 0.999 ) * step( 0.001, sp.y ) * step( sp.y, 0.999 ) * step( 0.0, sp.z ) * step( sp.z, 1.0 );
    float dz = clamp( sp.z + uG4ShadowParams.y, 0.0, 1.0 );
    float s = 0.25 * (
      texture( uG4ShadowMap0, vec3( clamp( sp.xy + vec2( -0.75 * texel, -0.75 * texel ), vec2( 0.001 ), vec2( 0.999 ) ), dz ) ) +
      texture( uG4ShadowMap0, vec3( clamp( sp.xy + vec2(  0.75 * texel, -0.75 * texel ), vec2( 0.001 ), vec2( 0.999 ) ), dz ) ) +
      texture( uG4ShadowMap0, vec3( clamp( sp.xy + vec2( -0.75 * texel,  0.75 * texel ), vec2( 0.001 ), vec2( 0.999 ) ), dz ) ) +
      texture( uG4ShadowMap0, vec3( clamp( sp.xy + vec2(  0.75 * texel,  0.75 * texel ), vec2( 0.001 ), vec2( 0.999 ) ), dz ) )
    );
    return mix( 1.0, s, inB );
  }
  float bias0 = max( uG4ShadowParams.y, 0.0005 );
  float bias1 = bias0 * 1.6;
  vec3 sp0 = sc.xyz / max( sc.w, 1e-6 );
  vec2 uv0 = vec2( sp0.x * 0.5 + 0.5, 0.5 - sp0.y * 0.5 );
  float d0 = clamp( sp0.z - bias0, 0.0, 1.0 );
  float s0 = 0.25 * (
    texture( uG4ShadowMap0, vec3( clamp( uv0 + vec2( -1.35 * texel, -0.55 * texel ), vec2( 0.002 ), vec2( 0.998 ) ), d0 ) ) +
    texture( uG4ShadowMap0, vec3( clamp( uv0 + vec2(  1.35 * texel,  0.55 * texel ), vec2( 0.002 ), vec2( 0.998 ) ), d0 ) ) +
    texture( uG4ShadowMap0, vec3( clamp( uv0 + vec2( -0.55 * texel,  1.35 * texel ), vec2( 0.002 ), vec2( 0.998 ) ), d0 ) ) +
    texture( uG4ShadowMap0, vec3( clamp( uv0 + vec2(  0.55 * texel, -1.35 * texel ), vec2( 0.002 ), vec2( 0.998 ) ), d0 ) )
  );
  float in0 = step( 0.004, uv0.x ) * step( uv0.x, 0.996 ) * step( 0.004, uv0.y ) * step( uv0.y, 0.996 ) * step( 0.0, sp0.z ) * step( sp0.z, 1.0 );
  float v0 = mix( 1.0, s0, in0 );
  vec3 sp1 = vG4ShadowCoord1.xyz / max( vG4ShadowCoord1.w, 1e-6 );
  vec2 uv1 = vec2( sp1.x * 0.5 + 0.5, 0.5 - sp1.y * 0.5 );
  float d1 = clamp( sp1.z - bias1, 0.0, 1.0 );
  float s1 = texture( uG4ShadowMap1, vec3( clamp( uv1, vec2( 0.002 ), vec2( 0.998 ) ), d1 ) );
  float in1 = step( 0.004, uv1.x ) * step( uv1.x, 0.996 ) * step( 0.004, uv1.y ) * step( uv1.y, 0.996 ) * step( 0.0, sp1.z ) * step( sp1.z, 1.0 );
  float v1 = mix( 1.0, s1, in1 );
  float vis = vG4ViewDepth < uG4ShadowParams.z ? v0 : v1;
  return mix( 1.0, vis, uG4ShadowParams.w );
}
float g4EvalShadow() {
  return g4EvalShadowCoord( vG4ShadowCoord0 );
}
#endif`,
  shadowmap_fragment: ``,
  fog_pars_vertex: `#ifdef USE_FOG\nvarying float vFogDepth;\n#endif`,
  fog_vertex: `#ifdef USE_FOG\nvFogDepth = - mvPosition.z;\n#endif`,
  fog_pars_fragment: `#ifdef USE_FOG\nuniform vec3 fogColor;\nvarying float vFogDepth;\n#ifdef FOG_EXP2\nuniform float fogDensity;\n#else\nuniform float fogNear;\nuniform float fogFar;\n#endif\n#endif`,
  fog_fragment: `#ifdef USE_FOG\n#ifdef FOG_EXP2\nfloat fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );\n#else\nfloat fogFactor = smoothstep( fogNear, fogFar, vFogDepth );\n#endif\ngl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor, clamp( fogFactor, 0.0, 1.0 ) );\n#endif`,
  map_pars_fragment: `#ifdef USE_MAP\nuniform sampler2D map;\n#endif`,
  map_fragment: `#ifdef USE_MAP\nvec4 sampledDiffuseColor = texture2D( map, vMapUv );\ndiffuseColor *= sampledDiffuseColor;\n#endif`,
  alphamap_pars_fragment: `#ifdef USE_ALPHAMAP\nuniform sampler2D alphaMap;\n#endif`,
  alphamap_fragment: `#ifdef USE_ALPHAMAP\ndiffuseColor.a *= texture2D( alphaMap, vAlphaMapUv ).g;\n#endif`,
  alphatest_pars_fragment: `#ifdef USE_ALPHATEST\nuniform float alphaTest;\n#endif`,
  alphatest_fragment: `#ifdef USE_ALPHATEST\nif ( diffuseColor.a < alphaTest ) discard;\n#endif`,
  aomap_pars_fragment: `#ifdef USE_AOMAP\nuniform sampler2D aoMap;\nuniform float aoMapIntensity;\n#endif`,
  aomap_fragment: `#ifdef USE_AOMAP\nfloat ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;\nreflectedLight.indirectDiffuse *= ambientOcclusion;\n#endif`,
  emissivemap_pars_fragment: `#ifdef USE_EMISSIVEMAP\nuniform sampler2D emissiveMap;\n#endif`,
  emissivemap_fragment: `#ifdef USE_EMISSIVEMAP\nvec4 emissiveColor = texture2D( emissiveMap, vEmissiveMapUv );\ntotalEmissiveRadiance *= emissiveColor.rgb;\n#endif`,
  roughnessmap_pars_fragment: `#ifdef USE_ROUGHNESSMAP\nuniform sampler2D roughnessMap;\n#endif`,
  roughnessmap_fragment: `float roughnessFactor = roughness;\n#ifdef USE_ROUGHNESSMAP\nvec4 texelRoughness = texture2D( roughnessMap, vRoughnessMapUv );\nroughnessFactor *= texelRoughness.g;\n#endif`,
  metalnessmap_pars_fragment: `#ifdef USE_METALNESSMAP\nuniform sampler2D metalnessMap;\n#endif`,
  metalnessmap_fragment: `float metalnessFactor = metalness;\n#ifdef USE_METALNESSMAP\nvec4 texelMetalness = texture2D( metalnessMap, vMetalnessMapUv );\nmetalnessFactor *= texelMetalness.b;\n#endif`,
  normal_pars_vertex: `varying vec3 vNormal;`,
  normal_pars_fragment: `varying vec3 vNormal;\n#ifdef USE_NORMALMAP\nuniform sampler2D normalMap;\nuniform vec2 normalScale;\n#endif`,
  normal_fragment_begin: `float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;
vec3 normal = normalize( vNormal );
#ifdef DOUBLE_SIDED
normal *= faceDirection;
#endif
vec3 geometryNormal = normal;
vec3 geometryViewDir = normalize( vViewPosition );
#ifdef USE_UV
vec3 g4_q0 = dFdx( - vViewPosition );
vec3 g4_q1 = - dFdy( - vViewPosition );
vec2 g4_st0 = dFdx( vUv );
vec2 g4_st1 = - dFdy( vUv );
vec3 g4_q1p = cross( g4_q1, normal );
vec3 g4_q0p = cross( normal, g4_q0 );
vec3 g4_T = g4_q1p * g4_st0.x + g4_q0p * g4_st1.x;
vec3 g4_B = g4_q1p * g4_st0.y + g4_q0p * g4_st1.y;
float g4_det = max( dot( g4_T, g4_T ), dot( g4_B, g4_B ) );
float g4_sc = ( g4_det == 0.0 ) ? 0.0 : faceDirection * inversesqrt( g4_det );
mat3 tbn = mat3( g4_T * g4_sc, g4_B * g4_sc, normal );
#else
vec3 g4_up = abs( normal.y ) < 0.999 ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 );
vec3 g4_t = normalize( cross( g4_up, normal ) );
mat3 tbn = mat3( g4_t, cross( normal, g4_t ), normal );
#endif`,
  normal_fragment_maps: `#ifdef USE_NORMALMAP\nvec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;\nmapN.xy *= normalScale;\nnormal = normalize( tbn * mapN );\n#endif`,
  lights_pars_begin: `struct DirectionalLight { vec3 direction; vec3 color; };
uniform vec3 uG4SunDir;
uniform vec3 uG4SunColor;
uniform vec3 uG4RimDir;
uniform vec3 uG4RimColor;
uniform vec3 uG4AmbientColor;
uniform vec3 uG4HemiSkyColor;
uniform vec3 uG4HemiGroundColor;
uniform vec3 uG4HemiDir;
void getDirectionalLightInfo( in DirectionalLight directionalLight, out IncidentLight directLight ) {
  directLight.color = directionalLight.color;
  directLight.direction = directionalLight.direction;
  directLight.visible = true;
}`,
  lights_physical_pars_fragment: `struct PhysicalMaterial { vec3 diffuseColor; float roughness; vec3 specularColor; float specularF90; };
float D_GGX_G4( float a, float nh ) { float a2 = a * a; float d = nh * nh * ( a2 - 1.0 ) + 1.0; return a2 / max( PI * d * d, 1e-6 ); }
float V_GGX_G4( float a, float nv, float nl ) { float a2 = a * a; float gv = nl * sqrt( nv * nv * ( 1.0 - a2 ) + a2 ); float gl = nv * sqrt( nl * nl * ( 1.0 - a2 ) + a2 ); return 0.5 / max( gv + gl, 1e-5 ); }
vec3 F_Schlick_G4( vec3 f0, float vh ) { float x = clamp( 1.0 - vh, 0.0, 1.0 ); float x2 = x * x; return f0 + ( vec3( 1.0 ) - f0 ) * ( x2 * x2 * x ); }
void RE_Direct_Physical( in IncidentLight directLight, in GeometricContext geometry, in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  float dotNL = saturate( dot( geometry.normal, directLight.direction ) );
  if ( dotNL <= 0.0 ) return;
  float dotNV = max( dot( geometry.normal, geometry.viewDir ), 1e-4 );
  vec3 H = normalize( geometry.viewDir + directLight.direction );
  float dotNH = saturate( dot( geometry.normal, H ) );
  float dotVH = saturate( dot( geometry.viewDir, H ) );
  float a = max( material.roughness * material.roughness, 0.0025 );
  vec3 F = F_Schlick_G4( material.specularColor, dotVH );
  vec3 spec = F * D_GGX_G4( a, dotNH ) * V_GGX_G4( a, dotNV, dotNL );
  vec3 diff = material.diffuseColor * RECIPROCAL_PI;
  reflectedLight.directDiffuse += dotNL * directLight.color * diff;
  reflectedLight.directSpecular += dotNL * directLight.color * spec;
}
#define RE_Direct RE_Direct_Physical`,
  lights_physical_fragment: `PhysicalMaterial material;\nmaterial.diffuseColor = diffuseColor.rgb * ( 1.0 - metalnessFactor );\nmaterial.roughness = max( roughnessFactor, 0.0525 );\nmaterial.specularColor = mix( vec3( 0.04 ), diffuseColor.rgb, metalnessFactor );\nmaterial.specularF90 = 1.0;`,
  lights_fragment_begin: `GeometricContext geometry;
geometry.position = -vViewPosition;
geometry.normal = normal;
geometry.viewDir = normalize( vViewPosition );
IncidentLight directLight;
#if ( NUM_DIR_LIGHTS > 0 )
DirectionalLight directionalLight;
for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
  directionalLight = directionalLights[ i ];
  getDirectionalLightInfo( directionalLight, directLight );
  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
  directLight.color *= g4EvalShadowCoord( vDirectionalShadowCoord[ i ] );
  #endif
  RE_Direct( directLight, geometry, material, reflectedLight );
}
if ( dot( uG4RimColor, uG4RimColor ) > 1e-6 ) {
  DirectionalLight g4RimLight;
  g4RimLight.direction = normalize( uG4RimDir );
  g4RimLight.color = uG4RimColor;
  getDirectionalLightInfo( g4RimLight, directLight );
  RE_Direct( directLight, geometry, material, reflectedLight );
}
#endif
vec3 g4HemiCol = mix( uG4HemiGroundColor, uG4HemiSkyColor, 0.5 * dot( normal, normalize( uG4HemiDir ) ) + 0.5 );
reflectedLight.indirectDiffuse += ( uG4AmbientColor + g4HemiCol ) * material.diffuseColor * RECIPROCAL_PI;`,
  lights_fragment_maps: `#ifdef USE_ENVMAP
{
  vec3 g4_wN = normalize( vec3( dot( viewMatrix[0].xyz, geometry.normal ), dot( viewMatrix[1].xyz, geometry.normal ), dot( viewMatrix[2].xyz, geometry.normal ) ) );
  vec3 g4_wV = normalize( vec3( dot( viewMatrix[0].xyz, geometry.viewDir ), dot( viewMatrix[1].xyz, geometry.viewDir ), dot( viewMatrix[2].xyz, geometry.viewDir ) ) );
  vec3 g4_wR = reflect( -g4_wV, g4_wN );
  float g4_dLod = max( uG4EnvMaxLod - 2.0, 0.0 );
  vec3 g4_tUp = abs( g4_wN.y ) < 0.99 ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 );
  vec3 g4_tX = normalize( cross( g4_tUp, g4_wN ) );
  vec3 g4_tY = cross( g4_wN, g4_tX );
  vec3 g4_irr = (
    textureLod( envMap, g4_wN, g4_dLod ).rgb * 2.0 +
    textureLod( envMap, normalize( g4_wN + g4_tX * 0.7 ), g4_dLod ).rgb +
    textureLod( envMap, normalize( g4_wN - g4_tX * 0.7 ), g4_dLod ).rgb +
    textureLod( envMap, normalize( g4_wN + g4_tY * 0.7 ), g4_dLod ).rgb +
    textureLod( envMap, normalize( g4_wN - g4_tY * 0.7 ), g4_dLod ).rgb
  ) * ( 1.0 / 6.0 );
  reflectedLight.indirectDiffuse += g4_irr * material.diffuseColor * envMapIntensity;
  float g4_sLod = clamp( material.roughness * ( 2.0 - material.roughness ) * uG4EnvMaxLod, 0.0, uG4EnvMaxLod );
  vec3 g4_rad = textureLod( envMap, g4_wR, g4_sLod ).rgb;
  float g4_nv = max( dot( geometry.normal, geometry.viewDir ), 1e-4 );
  vec3 g4_fRough = material.specularColor + ( max( vec3( 1.0 - material.roughness ), material.specularColor ) - material.specularColor ) * pow( clamp( 1.0 - g4_nv, 0.0, 1.0 ), 5.0 );
  reflectedLight.indirectSpecular += g4_rad * g4_fRough * envMapIntensity;
}
#endif`,
  lights_fragment_end: ``,
  envmap_pars_fragment: `#ifdef USE_ENVMAP
uniform samplerCube envMap;
uniform float envMapIntensity;
uniform float uG4EnvMaxLod;
#endif`,
  envmap_fragment: ``,
  opaque_fragment: `#ifdef OPAQUE\ndiffuseColor.a = 1.0;\n#endif\ngl_FragColor = vec4( outgoingLight, diffuseColor.a );`,
  output_fragment: `gl_FragColor = vec4( outgoingLight, diffuseColor.a );`,
  tonemapping_fragment: `#ifdef USE_NEUTRAL_TONEMAP
vec3 g4_nc = max( gl_FragColor.rgb * uG4Exposure, vec3( 0.0 ) );
float g4_x = min( g4_nc.r, min( g4_nc.g, g4_nc.b ) );
float g4_ofs = g4_x < 0.08 ? g4_x - 6.25 * g4_x * g4_x : 0.04;
g4_nc -= vec3( g4_ofs );
float g4_pk = max( g4_nc.r, max( g4_nc.g, g4_nc.b ) );
if ( g4_pk >= 0.76 ) {
  float g4_d = 0.24;
  float g4_np = 1.0 - g4_d * g4_d / ( g4_pk + g4_d - 0.76 );
  g4_nc *= g4_np / g4_pk;
  float g4_g = 1.0 - 1.0 / ( 0.15 * ( g4_pk - g4_np ) + 1.0 );
  g4_nc = mix( g4_nc, vec3( g4_np ), g4_g );
}
gl_FragColor.rgb = clamp( g4_nc, vec3( 0.0 ), vec3( 1.0 ) );
#endif`,
  colorspace_fragment: `#if defined( USE_SRGB_OUTPUT ) || defined( USE_NEUTRAL_TONEMAP )
vec3 g4_lin = clamp( gl_FragColor.rgb, vec3( 0.0 ), vec3( 1.0 ) );
gl_FragColor.rgb = mix( g4_lin * 12.92, pow( g4_lin, vec3( 1.0 / 2.4 ) ) * 1.055 - 0.055, step( vec3( 0.0031308 ), g4_lin ) );
#endif`,
  dithering_fragment: ``,
  meshphysical_vert: /* glsl */ `
varying vec3 vViewPosition;
#include <common>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <fog_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
  #include <uv_vertex>
  #include <color_vertex>
  #include <beginnormal_vertex>
  #include <morphnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <defaultnormal_vertex>
  #include <normal_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #include <skinning_vertex>
  #include <project_vertex>
  #include <logdepthbuf_vertex>
  #include <clipping_planes_vertex>
  vViewPosition = - mvPosition.xyz;
  #include <worldpos_vertex>
  #include <shadowmap_vertex>
  #include <fog_vertex>
}
`,
  meshphysical_frag: /* glsl */ `
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float roughness;
uniform float metalness;
uniform float opacity;
uniform float uG4IsOrtho;
#define isOrthographic ( uG4IsOrtho > 0.5 )
#ifdef USE_NEUTRAL_TONEMAP
uniform float uG4Exposure;
#endif
varying vec3 vViewPosition;
#include <common>
#include <uv_pars_fragment>
#include <color_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <aomap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_physical_pars_fragment>
#include <shadowmap_pars_fragment>
#include <roughnessmap_pars_fragment>
#include <metalnessmap_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
  #ifdef USE_SHADOWMAP
  vec4 vDirectionalShadowCoord[ 1 ];
  vDirectionalShadowCoord[ 0 ] = vG4ShadowCoord0;
  #endif
  #if ( NUM_DIR_LIGHTS > 0 )
  DirectionalLight directionalLights[ NUM_DIR_LIGHTS ];
  directionalLights[ 0 ].direction = normalize( uG4SunDir );
  directionalLights[ 0 ].color = uG4SunColor;
  #endif
  #include <clipping_planes_fragment>
  vec4 diffuseColor = vec4( diffuse, opacity );
  ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
  vec3 totalEmissiveRadiance = emissive;
  #include <logdepthbuf_fragment>
  #include <map_fragment>
  #include <color_fragment>
  #include <alphamap_fragment>
  #include <alphatest_fragment>
  #include <roughnessmap_fragment>
  #include <metalnessmap_fragment>
  #include <normal_fragment_begin>
  #include <normal_fragment_maps>
  #include <emissivemap_fragment>
  #include <lights_physical_fragment>
  #include <lights_fragment_begin>
  #include <lights_fragment_maps>
  #include <lights_fragment_end>
  #include <aomap_fragment>
  vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;
  vec3 totalSpecular = reflectedLight.directSpecular + reflectedLight.indirectSpecular;
  vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;
  #include <opaque_fragment>
  #include <fog_fragment>
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <dithering_fragment>
}
`,
  meshbasic_vert: `
#include <common>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <fog_pars_vertex>
void main() {
  #include <uv_vertex>
  #include <color_vertex>
  #include <skinbase_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #include <skinning_vertex>
  #include <project_vertex>
  #include <worldpos_vertex>
  #include <fog_vertex>
}
`,
  meshbasic_frag: `
uniform vec3 diffuse;
uniform float opacity;
#ifdef USE_NEUTRAL_TONEMAP
uniform float uG4Exposure;
#endif
#include <common>
#include <uv_pars_fragment>
#include <color_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <fog_pars_fragment>
void main() {
  vec4 diffuseColor = vec4( diffuse, opacity );
  #include <map_fragment>
  #include <color_fragment>
  #include <alphamap_fragment>
  #include <alphatest_fragment>
  vec3 outgoingLight = diffuseColor.rgb;
  #include <output_fragment>
  #include <fog_fragment>
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`,
  depth_vert: `
#include <common>
#include <uv_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
void main() {
  #include <uv_vertex>
  #include <skinbase_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #include <skinning_vertex>
  #include <project_vertex>
  #include <worldpos_vertex>
}
`,
  depth_frag: `
uniform float opacity;
#include <common>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
void main() {
  vec4 diffuseColor = vec4( 1.0, 1.0, 1.0, opacity );
  #include <map_fragment>
  #include <alphamap_fragment>
  #include <alphatest_fragment>
  #ifndef G4_DEPTH_ONLY
  gl_FragColor = vec4( vec3( gl_FragCoord.z ), 1.0 );
  #endif
}
`,
  shadow_vert: `
#include <common>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <fog_pars_vertex>
void main() {
  #include <beginnormal_vertex>
  #include <morphnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <defaultnormal_vertex>
  #include <begin_vertex>
  #include <morphtarget_vertex>
  #include <skinning_vertex>
  #include <project_vertex>
  #include <logdepthbuf_vertex>
  #include <worldpos_vertex>
  #include <shadowmap_vertex>
  #include <fog_vertex>
}
`,
  shadow_frag: `
uniform vec3 diffuse;
uniform float opacity;
#include <common>
#include <fog_pars_fragment>
#include <shadowmap_pars_fragment>
void main() {
  #ifdef USE_SHADOWMAP
  float g4_sunShadow = g4EvalShadow();
  #else
  float g4_sunShadow = 1.0;
  #endif
  gl_FragColor = vec4( diffuse, opacity * ( 1.0 - g4_sunShadow ) );
  #include <fog_fragment>
  #include <colorspace_fragment>
}
`,
};

export const UniformsLib = {
  common: {
    diffuse: { value: new Color(0xffffff) },
    opacity: { value: 1.0 },
    map: { value: null },
    mapTransform: { value: new Matrix3() },
    alphaMap: { value: null },
    alphaTest: { value: 0 },
  },
  aomap: { aoMap: { value: null }, aoMapIntensity: { value: 1 } },
  emissivemap: { emissiveMap: { value: null } },
  normalmap: { normalMap: { value: null }, normalScale: { value: new Vector2(1, 1) } },
  roughnessmap: { roughnessMap: { value: null } },
  metalnessmap: { metalnessMap: { value: null } },
  fog: { fogDensity: { value: 0.00025 }, fogNear: { value: 1 }, fogFar: { value: 1000 }, fogColor: { value: new Color(0xffffff) } },
  lights: { ambientLightColor: { value: [] } },
  points: { diffuse: { value: new Color(0xffffff) }, opacity: { value: 1 }, size: { value: 1 }, scale: { value: 1 }, map: { value: null } },
};

/** Clone uniform map while preserving live JS getter descriptors (`{ get value() { ... } }`)! */
export function cloneUniforms(src) {
  const dst = {};
  if (!src) return dst;
  for (const u of Object.keys(src)) {
    const entry = src[u];
    if (!entry || typeof entry !== 'object') { dst[u] = entry; continue; }
    const desc = Object.getOwnPropertyDescriptor(entry, 'value');
    if (desc && (desc.get || desc.set)) {
      dst[u] = Object.defineProperty({}, 'value', desc);
      continue;
    }
    const v = entry.value;
    let cloned = v;
    if (v && typeof v.clone === 'function') cloned = v.clone();
    else if (Array.isArray(v)) cloned = v.slice();
    dst[u] = { value: cloned };
  }
  return dst;
}

export function mergeUniforms(list) {
  const merged = {};
  for (const src of list) {
    const c = cloneUniforms(src);
    for (const k of Object.keys(c)) {
      const desc = Object.getOwnPropertyDescriptor(c, k);
      Object.defineProperty(merged, k, desc);
    }
  }
  return merged;
}

export const UniformsUtils = {
  clone: cloneUniforms,
  merge: mergeUniforms,
  cloneUniforms,
  mergeUniforms,
};

const makeStdUniforms = () => mergeUniforms([
  UniformsLib.common, UniformsLib.aomap, UniformsLib.emissivemap, UniformsLib.normalmap,
  UniformsLib.roughnessmap, UniformsLib.metalnessmap, UniformsLib.fog, UniformsLib.lights,
  { emissive: { value: new Color(0x000000) }, roughness: { value: 1 }, metalness: { value: 0 }, ior: { value: 1.5 } },
]);

export const ShaderLib = {
  basic: { uniforms: mergeUniforms([UniformsLib.common, UniformsLib.fog]), vertexShader: ShaderChunk.meshbasic_vert, fragmentShader: ShaderChunk.meshbasic_frag },
  lambert: { uniforms: makeStdUniforms(), vertexShader: ShaderChunk.meshphysical_vert, fragmentShader: ShaderChunk.meshphysical_frag },
  phong: { uniforms: makeStdUniforms(), vertexShader: ShaderChunk.meshphysical_vert, fragmentShader: ShaderChunk.meshphysical_frag },
  standard: { uniforms: makeStdUniforms(), vertexShader: ShaderChunk.meshphysical_vert, fragmentShader: ShaderChunk.meshphysical_frag },
  physical: { uniforms: makeStdUniforms(), vertexShader: ShaderChunk.meshphysical_vert, fragmentShader: ShaderChunk.meshphysical_frag },
  depth: { uniforms: mergeUniforms([UniformsLib.common]), vertexShader: ShaderChunk.depth_vert, fragmentShader: ShaderChunk.depth_frag },
  shadow: { uniforms: mergeUniforms([UniformsLib.common, UniformsLib.fog]), vertexShader: ShaderChunk.shadow_vert, fragmentShader: ShaderChunk.shadow_frag },
  distanceRGBA: { uniforms: mergeUniforms([UniformsLib.common, { referencePosition: { value: new Vector3() }, nearDistance: { value: 1 }, farDistance: { value: 1000 } }]), vertexShader: ShaderChunk.depth_vert, fragmentShader: ShaderChunk.depth_frag },
  points: { uniforms: mergeUniforms([UniformsLib.points, UniformsLib.fog]), vertexShader: ShaderChunk.meshbasic_vert, fragmentShader: ShaderChunk.meshbasic_frag },
  dashed: { uniforms: mergeUniforms([UniformsLib.common, UniformsLib.fog]), vertexShader: ShaderChunk.meshbasic_vert, fragmentShader: ShaderChunk.meshbasic_frag },
  sprite: { uniforms: mergeUniforms([UniformsLib.common, UniformsLib.fog]), vertexShader: ShaderChunk.meshbasic_vert, fragmentShader: ShaderChunk.meshbasic_frag },
};
