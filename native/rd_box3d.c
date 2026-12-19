// Flat C API over Box3D for articulated-ragdoll worlds (the WASM boundary of waifu-physics).
//
// Contract (see README.md, "WASM boundary"):
// * Every function takes a world handle returned by rd_world_create (a pointer into WASM memory).
// * Vectors and transforms are passed through float buffers in WASM memory. Every float read from the
//   caller is validated here: a non-finite value returns RD_ERR_NONFINITE, and a quaternion is
//   normalised when its norm is within 1e-2 of 1 and rejected (RD_ERR_QUAT) otherwise. The Box3D release
//   build does not check its input (NaN hung the solver; a non-unit quaternion read out of bounds), so no
//   caller value reaches Box3D unchecked.
// * Bodies, joints and pins are addressed by indices into per-world tables. Destroying a body frees its
//   slot and the slots of everything Box3D destroys with it (its joints, a pin or the grab on it); freed
//   slots are reused, so a persistent world can replace bodies indefinitely. Allocation takes the next free
//   slot from a cursor; rd_reserve_bodies / rd_reserve_joints move the cursor to the start of a free run, so
//   a batch added next (a ragdoll) gets contiguous indices. A caller must forget an index it destroyed.
// * Batch calls (rd_track, rd_drive, rd_read, rd_set_bodies, rd_clamp_speeds) exist so that one frame
//   crosses the boundary a constant number of times, with no per-frame allocation.
#include "box3d/box3d.h"
#include <emscripten/emscripten.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define RD_MAX_BODIES 512
#define RD_MAX_JOINTS 1024
#define RD_MAX_PINS 8

#define RD_ERR_FULL ( -1 )
#define RD_ERR_NONFINITE ( -2 )
#define RD_ERR_QUAT ( -3 )
#define RD_ERR_INDEX ( -4 )
#define RD_ERR_PARAM ( -5 )
#define RD_ERR_STATE ( -6 )

// Default collision categories (rd_set_filter replaces them per body): static boxes and ragdoll capsules.
#define RD_CATEGORY_STATIC 1u
#define RD_CATEGORY_RAGDOLL 2u

enum
{
	RD_JOINT_SPHERICAL = 1,
	RD_JOINT_REVOLUTE = 2,
	RD_JOINT_FILTER = 3
};

typedef struct rdWorld
{
	b3WorldId id;
	int subSteps;
	float constraintHertz;
	float constraintDamping;
	b3BodyId bodies[RD_MAX_BODIES];
	unsigned char bodyValid[RD_MAX_BODIES];
	// One past the highest slot ever used (range checks), and where the next allocation starts looking.
	int bodyCount;
	int bodyCursor;
	b3JointId joints[RD_MAX_JOINTS];
	unsigned char jointKind[RD_MAX_JOINTS];
	int jointCount;
	int jointCursor;
	b3BodyId grabBody;
	b3JointId grabJoint;
	int hasGrab;
	b3BodyId pinBody[RD_MAX_PINS];
	b3JointId pinJoint[RD_MAX_PINS];
	unsigned char pinValid[RD_MAX_PINS];
} rdWorld;

static int allFinite( const float* v, int n )
{
	for ( int i = 0; i < n; ++i )
	{
		if ( !isfinite( v[i] ) )
			return 0;
	}
	return 1;
}

static int finiteScalar( float v )
{
	return isfinite( v ) ? 1 : 0;
}

// Reads a quaternion (x y z w) from q: normalised into *out. Returns 0 or an error code.
static int readQuat( const float* q, b3Quat* out )
{
	if ( !allFinite( q, 4 ) )
		return RD_ERR_NONFINITE;
	float n = sqrtf( q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] );
	if ( !( fabsf( n - 1.0f ) < 1.0e-2f ) )
		return RD_ERR_QUAT;
	float inv = 1.0f / n;
	*out = ( b3Quat ){ { q[0] * inv, q[1] * inv, q[2] * inv }, q[3] * inv };
	return 0;
}

// Reads a frame (p xyz, q xyzw: 7 floats).
static int readFrame( const float* f, b3Transform* out )
{
	if ( !allFinite( f, 3 ) )
		return RD_ERR_NONFINITE;
	out->p = ( b3Vec3 ){ f[0], f[1], f[2] };
	return readQuat( f + 3, &out->q );
}

static int readVec( const float* v, b3Vec3* out )
{
	if ( !allFinite( v, 3 ) )
		return RD_ERR_NONFINITE;
	*out = ( b3Vec3 ){ v[0], v[1], v[2] };
	return 0;
}

static int bodyOk( const rdWorld* w, int i )
{
	return w != NULL && i >= 0 && i < w->bodyCount && w->bodyValid[i];
}

// subSteps 1..64; contactHertz, maxLinearSpeed, constraintHertz <= 0 keep Box3D's defaults. softHertz, softDamping and
// softSpeed tune the contacts between soft-contact shapes (chain sets created with softContact: third_party/box3d-patches);
// each <= 0 takes the regular contact's value. Returns the handle, or 0 on invalid input or when Box3D has no free world slot.
EMSCRIPTEN_KEEPALIVE rdWorld* rd_world_create( float gx, float gy, float gz, int subSteps, float contactHertz, float maxLinearSpeed,
											   float constraintHertz, float constraintDamping, int enableSleep, float softHertz,
											   float softDamping, float softSpeed )
{
	const float values[10] = { gx, gy, gz, contactHertz, maxLinearSpeed, constraintHertz, constraintDamping, softHertz, softDamping, softSpeed };
	if ( !allFinite( values, 10 ) || subSteps < 1 || subSteps > 64 )
		return NULL;
	rdWorld* w = calloc( 1, sizeof( rdWorld ) );
	if ( w == NULL )
		return NULL;
	b3WorldDef def = b3DefaultWorldDef();
	def.gravity = ( b3Vec3 ){ gx, gy, gz };
	if ( contactHertz > 0.0f )
		def.contactHertz = contactHertz;
	if ( maxLinearSpeed > 0.0f )
		def.maximumLinearSpeed = maxLinearSpeed;
	def.softContactHertz = softHertz > 0.0f ? softHertz : def.contactHertz;
	def.softContactDampingRatio = softDamping > 0.0f ? softDamping : def.contactDampingRatio;
	def.softContactSpeed = softSpeed > 0.0f ? softSpeed : def.contactSpeed;
	def.enableSleep = enableSleep != 0;
	def.workerCount = 1;
	w->id = b3CreateWorld( &def );
	if ( B3_IS_NULL( w->id ) )
	{
		// Box3D's world table is full (B3_MAX_WORLDS live worlds).
		free( w );
		return NULL;
	}
	w->subSteps = subSteps;
	w->constraintHertz = constraintHertz;
	w->constraintDamping = constraintDamping > 0.0f ? constraintDamping : 2.0f;
	return w;
}

EMSCRIPTEN_KEEPALIVE void rd_world_destroy( rdWorld* w )
{
	if ( w == NULL )
		return;
	b3DestroyWorld( w->id );
	free( w );
}

// The next free body slot at or after the cursor (wrapping), or -1 when the table is full.
static int freeBodySlot( const rdWorld* w )
{
	for ( int k = 0; k < RD_MAX_BODIES; ++k )
	{
		int i = ( w->bodyCursor + k ) % RD_MAX_BODIES;
		if ( !w->bodyValid[i] )
			return i;
	}
	return -1;
}

static int freeJointSlot( const rdWorld* w )
{
	for ( int k = 0; k < RD_MAX_JOINTS; ++k )
	{
		int i = ( w->jointCursor + k ) % RD_MAX_JOINTS;
		if ( w->jointKind[i] == 0 )
			return i;
	}
	return -1;
}

// Records a created body in a free slot (callers check freeBodySlot first, before creating it).
static int addBody( rdWorld* w, b3BodyId id )
{
	int i = freeBodySlot( w );
	b3Body_SetUserData( id, (void*)(intptr_t)( i + 1 ) );
	w->bodies[i] = id;
	w->bodyValid[i] = 1;
	w->bodyCursor = i + 1;
	if ( i >= w->bodyCount )
		w->bodyCount = i + 1;
	return i;
}

// Static box (floor, seats, walls). frame: 7 floats; half: 3 floats.
EMSCRIPTEN_KEEPALIVE int rd_add_static_box( rdWorld* w, const float* frame, const float* half, float friction )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( freeBodySlot( w ) < 0 )
		return RD_ERR_FULL;
	b3Transform t;
	b3Vec3 h;
	int err = readFrame( frame, &t );
	if ( err == 0 )
		err = readVec( half, &h );
	if ( err != 0 )
		return err;
	if ( !finiteScalar( friction ) || !( h.x > 0.0f && h.y > 0.0f && h.z > 0.0f ) || friction < 0.0f )
		return RD_ERR_PARAM;
	b3BodyDef bd = b3DefaultBodyDef();
	bd.position = t.p;
	bd.rotation = t.q;
	b3BodyId id = b3CreateBody( w->id, &bd );
	b3ShapeDef sd = b3DefaultShapeDef();
	sd.baseMaterial.friction = friction;
	sd.filter.categoryBits = RD_CATEGORY_STATIC;
	b3BoxHull box = b3MakeBoxHull( h.x, h.y, h.z );
	b3CreateHullShape( id, &sd, &box.base );
	return addBody( w, id );
}

// Capsule body, created kinematic (kinematic = 1) or dynamic, enabled (enabled = 1) or disabled. frame: 7 floats (world
// pose); params: 12 floats c1 xyz, c2 xyz (body-local capsule centres), radius, density, friction, linearDamping,
// angularDamping, bullet.
EMSCRIPTEN_KEEPALIVE int rd_add_capsule( rdWorld* w, const float* frame, const float* params, int kinematic, int enabled )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( freeBodySlot( w ) < 0 )
		return RD_ERR_FULL;
	b3Transform t;
	int err = readFrame( frame, &t );
	if ( err != 0 )
		return err;
	if ( !allFinite( params, 12 ) )
		return RD_ERR_NONFINITE;
	float radius = params[6], density = params[7], friction = params[8], linDamp = params[9], angDamp = params[10];
	if ( !( radius > 0.0f ) || !( density > 0.0f ) || friction < 0.0f || linDamp < 0.0f || angDamp < 0.0f )
		return RD_ERR_PARAM;
	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = kinematic ? b3_kinematicBody : b3_dynamicBody;
	bd.position = t.p;
	bd.rotation = t.q;
	bd.linearDamping = linDamp;
	bd.angularDamping = angDamp;
	bd.isBullet = params[11] != 0.0f;
	// Disabled: in the world's tables only (no broad-phase proxy, no solver set, no island) until rd_set_enabled.
	bd.isEnabled = enabled != 0;
	b3BodyId id = b3CreateBody( w->id, &bd );
	b3ShapeDef sd = b3DefaultShapeDef();
	sd.density = density;
	sd.baseMaterial.friction = friction;
	sd.baseMaterial.rollingResistance = 0.1f;
	sd.filter.categoryBits = RD_CATEGORY_RAGDOLL;
	b3Capsule cap = { { params[0], params[1], params[2] }, { params[3], params[4], params[5] }, radius };
	b3CreateCapsuleShape( id, &sd, &cap );
	return addBody( w, id );
}

// Destroys a body with its shapes and joints. Its slot is freed, and so are the slots of what went with it:
// its joints, a pin on it (the pin's anchor is destroyed too) and the grab on it.
EMSCRIPTEN_KEEPALIVE int rd_destroy_body( rdWorld* w, int body )
{
	if ( !bodyOk( w, body ) )
		return RD_ERR_INDEX;
	b3DestroyBody( w->bodies[body] );
	w->bodyValid[body] = 0;
	for ( int j = 0; j < w->jointCount; ++j )
	{
		if ( w->jointKind[j] != 0 && !b3Joint_IsValid( w->joints[j] ) )
			w->jointKind[j] = 0;
	}
	for ( int p = 0; p < RD_MAX_PINS; ++p )
	{
		if ( w->pinValid[p] && !b3Joint_IsValid( w->pinJoint[p] ) )
		{
			b3DestroyBody( w->pinBody[p] );
			w->pinValid[p] = 0;
		}
	}
	if ( w->hasGrab && !b3Joint_IsValid( w->grabJoint ) )
	{
		b3DestroyBody( w->grabBody );
		w->hasGrab = 0;
	}
	return 0;
}

EMSCRIPTEN_KEEPALIVE float rd_body_mass( const rdWorld* w, int body )
{
	return bodyOk( w, body ) ? b3Body_GetMass( w->bodies[body] ) : -1.0f;
}

static int jointBase( rdWorld* w, int a, int b, const float* frames, b3JointDef* base )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( freeJointSlot( w ) < 0 )
		return RD_ERR_FULL;
	if ( !bodyOk( w, a ) || !bodyOk( w, b ) || a == b )
		return RD_ERR_INDEX;
	b3Transform fa, fb;
	int err = readFrame( frames, &fa );
	if ( err == 0 )
		err = readFrame( frames + 7, &fb );
	if ( err != 0 )
		return err;
	base->constraintHertz = w->constraintHertz > 0.0f ? w->constraintHertz : base->constraintHertz;
	base->constraintDampingRatio = w->constraintDamping;
	base->bodyIdA = w->bodies[a];
	base->bodyIdB = w->bodies[b];
	base->localFrameA = fa;
	base->localFrameB = fb;
	return 0;
}

// Records a created joint in a free slot (callers check freeJointSlot first, before creating it).
static int addJoint( rdWorld* w, b3JointId id, int kind )
{
	int j = freeJointSlot( w );
	w->joints[j] = id;
	w->jointKind[j] = (unsigned char)kind;
	w->jointCursor = j + 1;
	if ( j >= w->jointCount )
		w->jointCount = j + 1;
	return j;
}

// Spherical joint: cone about frame A z, twist about frame B z; spring (off until rd_drive) toward a target
// rotation of frame B relative to frame A; a velocity motor with a torque cap acts as joint friction.
// frames: 14 floats (frame A, frame B; body-local). limits: cone, twistLo, twistHi, frictionTorque.
EMSCRIPTEN_KEEPALIVE int rd_add_spherical( rdWorld* w, int a, int b, const float* frames, const float* limits )
{
	b3SphericalJointDef jd = b3DefaultSphericalJointDef();
	int err = jointBase( w, a, b, frames, &jd.base );
	if ( err != 0 )
		return err;
	if ( !allFinite( limits, 4 ) )
		return RD_ERR_NONFINITE;
	if ( limits[0] < 0.0f || limits[1] > limits[2] || limits[3] < 0.0f )
		return RD_ERR_PARAM;
	jd.enableConeLimit = limits[0] > 0.0f;
	jd.coneAngle = limits[0];
	jd.enableTwistLimit = true;
	jd.lowerTwistAngle = limits[1];
	jd.upperTwistAngle = limits[2];
	jd.enableSpring = false;
	jd.targetRotation = b3Quat_identity;
	jd.enableMotor = limits[3] > 0.0f;
	jd.maxMotorTorque = limits[3];
	return addJoint( w, b3CreateSphericalJoint( w->id, &jd ), RD_JOINT_SPHERICAL );
}

// Revolute (hinge) joint about the frame z axis. limits: lower, upper, frictionTorque.
EMSCRIPTEN_KEEPALIVE int rd_add_revolute( rdWorld* w, int a, int b, const float* frames, const float* limits )
{
	b3RevoluteJointDef jd = b3DefaultRevoluteJointDef();
	int err = jointBase( w, a, b, frames, &jd.base );
	if ( err != 0 )
		return err;
	if ( !allFinite( limits, 3 ) )
		return RD_ERR_NONFINITE;
	if ( limits[0] > limits[1] || limits[2] < 0.0f )
		return RD_ERR_PARAM;
	jd.enableLimit = true;
	jd.lowerAngle = limits[0];
	jd.upperAngle = limits[1];
	jd.enableSpring = false;
	jd.maxSpringTorque = 1.0e9f;
	jd.enableMotor = limits[2] > 0.0f;
	jd.maxMotorTorque = limits[2];
	return addJoint( w, b3CreateRevoluteJoint( w->id, &jd ), RD_JOINT_REVOLUTE );
}

// Disables collision between two bodies (a filter joint).
EMSCRIPTEN_KEEPALIVE int rd_disable_collision( rdWorld* w, int a, int b )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( freeJointSlot( w ) < 0 )
		return RD_ERR_FULL;
	if ( !bodyOk( w, a ) || !bodyOk( w, b ) || a == b )
		return RD_ERR_INDEX;
	b3FilterJointDef fd = b3DefaultFilterJointDef();
	fd.base.bodyIdA = w->bodies[a];
	fd.base.bodyIdB = w->bodies[b];
	return addJoint( w, b3CreateFilterJoint( w->id, &fd ), RD_JOINT_FILTER );
}

// Joint drives for joints [first, first + count): 6 floats each. Spherical: target quaternion (x y z w),
// hertz, damping ratio. Revolute: target angle, unused x3, hertz, damping ratio. hertz 0 disables the
// spring. All values are validated before any joint changes.
EMSCRIPTEN_KEEPALIVE int rd_drive( rdWorld* w, int first, int count, float* drives )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( first < 0 || count < 0 || first + count > w->jointCount )
		return RD_ERR_INDEX;
	for ( int i = 0; i < count; ++i )
	{
		float* d = drives + 6 * i;
		int kind = w->jointKind[first + i];
		if ( !allFinite( d, 6 ) )
			return RD_ERR_NONFINITE;
		if ( d[4] < 0.0f || d[5] < 0.0f )
			return RD_ERR_PARAM;
		if ( kind == RD_JOINT_SPHERICAL )
		{
			b3Quat q;
			int err = readQuat( d, &q );
			if ( err != 0 )
				return err;
			d[0] = q.v.x;
			d[1] = q.v.y;
			d[2] = q.v.z;
			d[3] = q.s;
		}
		else if ( kind != RD_JOINT_REVOLUTE )
		{
			return RD_ERR_INDEX;
		}
	}
	for ( int i = 0; i < count; ++i )
	{
		const float* d = drives + 6 * i;
		b3JointId id = w->joints[first + i];
		if ( w->jointKind[first + i] == RD_JOINT_SPHERICAL )
		{
			b3SphericalJoint_SetTargetRotation( id, ( b3Quat ){ { d[0], d[1], d[2] }, d[3] } );
			b3SphericalJoint_EnableSpring( id, d[4] > 0.0f );
			b3SphericalJoint_SetSpringHertz( id, d[4] );
			b3SphericalJoint_SetSpringDampingRatio( id, d[5] );
		}
		else
		{
			// The public drive accepts radians, but Box3D requires a
			// principal angle even though its spring unwinds the error.
			float target = fabsf( d[0] ) > B3_PI ? b3UnwindAngle( d[0] ) : d[0];
			b3RevoluteJoint_SetTargetAngle( id, target );
			b3RevoluteJoint_EnableSpring( id, d[4] > 0.0f );
			b3RevoluteJoint_SetSpringHertz( id, d[4] );
			b3RevoluteJoint_SetSpringDampingRatio( id, d[5] );
		}
	}
	return 0;
}

// Body type for bodies [first, first + count): kinematic != 0 or dynamic.
EMSCRIPTEN_KEEPALIVE int rd_set_kinematic( rdWorld* w, int first, int count, int kinematic )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
	{
		if ( !w->bodyValid[i] )
			return RD_ERR_INDEX;
	}
	for ( int i = first; i < first + count; ++i )
		b3Body_SetType( w->bodies[i], kinematic ? b3_kinematicBody : b3_dynamicBody );
	return 0;
}

// Teleports bodies [first, first + count): 13 floats each (p, q xyzw, linear v, angular w). Validated first.
EMSCRIPTEN_KEEPALIVE int rd_set_bodies( rdWorld* w, int first, int count, const float* states )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	for ( int i = 0; i < count; ++i )
	{
		const float* s = states + 13 * i;
		b3Transform t;
		int err = readFrame( s, &t );
		if ( err != 0 )
			return err;
		if ( !allFinite( s + 7, 6 ) )
			return RD_ERR_NONFINITE;
		if ( !w->bodyValid[first + i] )
			return RD_ERR_INDEX;
	}
	for ( int i = 0; i < count; ++i )
	{
		const float* s = states + 13 * i;
		b3Transform t;
		readFrame( s, &t );
		b3BodyId id = w->bodies[first + i];
		b3Body_SetTransform( id, t.p, t.q );
		b3Body_SetLinearVelocity( id, ( b3Vec3 ){ s[7], s[8], s[9] } );
		b3Body_SetAngularVelocity( id, ( b3Vec3 ){ s[10], s[11], s[12] } );
	}
	return 0;
}

// Kinematic tracking: moves bodies [first, first + count) toward target frames (7 floats each) over timeStep,
// giving them the matching velocities. Validated first.
EMSCRIPTEN_KEEPALIVE int rd_track( rdWorld* w, int first, int count, const float* frames, float timeStep )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	if ( !( timeStep > 0.0f ) || !finiteScalar( timeStep ) )
		return RD_ERR_PARAM;
	for ( int i = 0; i < count; ++i )
	{
		b3Transform t;
		int err = readFrame( frames + 7 * i, &t );
		if ( err != 0 )
			return err;
		if ( !w->bodyValid[first + i] )
			return RD_ERR_INDEX;
	}
	for ( int i = 0; i < count; ++i )
	{
		b3Transform t;
		readFrame( frames + 7 * i, &t );
		b3WorldTransform target = { t.p, t.q };
		b3Body_SetTargetTransform( w->bodies[first + i], target, timeStep, true );
	}
	return 0;
}

// Reads bodies [first, first + count) into out: 13 floats each (p, q xyzw, v, w).
EMSCRIPTEN_KEEPALIVE int rd_read( rdWorld* w, int first, int count, float* out )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	for ( int i = 0; i < count; ++i )
	{
		float* o = out + 13 * i;
		if ( !w->bodyValid[first + i] )
			return RD_ERR_INDEX;
		b3BodyId id = w->bodies[first + i];
		b3WorldTransform t = b3Body_GetTransform( id );
		b3Vec3 v = b3Body_GetLinearVelocity( id );
		b3Vec3 a = b3Body_GetAngularVelocity( id );
		o[0] = t.p.x;
		o[1] = t.p.y;
		o[2] = t.p.z;
		o[3] = t.q.v.x;
		o[4] = t.q.v.y;
		o[5] = t.q.v.z;
		o[6] = t.q.s;
		o[7] = v.x;
		o[8] = v.y;
		o[9] = v.z;
		o[10] = a.x;
		o[11] = a.y;
		o[12] = a.z;
	}
	return 0;
}

// Per-body speed clamp after a step (the single-frame distal spin guard): limits holds 2 floats per body
// (max linear m/s, max angular rad/s; <= 0 means no limit). Returns the number of bodies clamped.
EMSCRIPTEN_KEEPALIVE int rd_clamp_speeds( rdWorld* w, int first, int count, const float* limits )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	if ( !allFinite( limits, 2 * count ) )
		return RD_ERR_NONFINITE;
	int clamped = 0;
	for ( int i = 0; i < count; ++i )
	{
		if ( !w->bodyValid[first + i] )
			continue;
		b3BodyId id = w->bodies[first + i];
		float maxLin = limits[2 * i], maxAng = limits[2 * i + 1];
		if ( maxLin > 0.0f )
		{
			b3Vec3 v = b3Body_GetLinearVelocity( id );
			float s = sqrtf( v.x * v.x + v.y * v.y + v.z * v.z );
			if ( s > maxLin )
			{
				float k = maxLin / s;
				b3Body_SetLinearVelocity( id, ( b3Vec3 ){ v.x * k, v.y * k, v.z * k } );
				clamped++;
			}
		}
		if ( maxAng > 0.0f )
		{
			b3Vec3 a = b3Body_GetAngularVelocity( id );
			float s = sqrtf( a.x * a.x + a.y * a.y + a.z * a.z );
			if ( s > maxAng )
			{
				float k = maxAng / s;
				b3Body_SetAngularVelocity( id, ( b3Vec3 ){ a.x * k, a.y * k, a.z * k } );
				clamped++;
			}
		}
	}
	return clamped;
}

EMSCRIPTEN_KEEPALIVE int rd_step( rdWorld* w, float timeStep )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( !( timeStep > 0.0f ) || !finiteScalar( timeStep ) )
		return RD_ERR_PARAM;
	b3World_Step( w->id, timeStep, w->subSteps );
	return 0;
}

EMSCRIPTEN_KEEPALIVE int rd_awake_body_count( const rdWorld* w )
{
	return w == NULL ? RD_ERR_STATE : b3World_GetAwakeBodyCount( w->id );
}

// Grab ("hand of god"): a kinematic body at target + a motor joint (linear spring, force cap, angular
// friction) to a body-local point. params: local xyz, target xyz, hertz, damping, maxForce, maxTorque.
EMSCRIPTEN_KEEPALIVE int rd_grab( rdWorld* w, int body, const float* params )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( w->hasGrab )
		return RD_ERR_STATE;
	if ( !bodyOk( w, body ) )
		return RD_ERR_INDEX;
	if ( !allFinite( params, 10 ) )
		return RD_ERR_NONFINITE;
	if ( params[6] < 0.0f || params[7] < 0.0f || params[8] < 0.0f || params[9] < 0.0f )
		return RD_ERR_PARAM;
	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = b3_kinematicBody;
	bd.position = ( b3Vec3 ){ params[3], params[4], params[5] };
	bd.enableSleep = false;
	w->grabBody = b3CreateBody( w->id, &bd );
	b3MotorJointDef jd = b3DefaultMotorJointDef();
	jd.base.bodyIdA = w->grabBody;
	jd.base.bodyIdB = w->bodies[body];
	jd.base.localFrameB.p = ( b3Vec3 ){ params[0], params[1], params[2] };
	jd.linearHertz = params[6];
	jd.linearDampingRatio = params[7];
	jd.maxSpringForce = params[8];
	jd.maxVelocityTorque = params[9];
	w->grabJoint = b3CreateMotorJoint( w->id, &jd );
	b3Body_SetAwake( w->bodies[body], true );
	w->hasGrab = 1;
	return 0;
}

EMSCRIPTEN_KEEPALIVE int rd_grab_move( rdWorld* w, float x, float y, float z, float timeStep )
{
	if ( w == NULL || !w->hasGrab )
		return RD_ERR_STATE;
	const float v[4] = { x, y, z, timeStep };
	if ( !allFinite( v, 4 ) )
		return RD_ERR_NONFINITE;
	if ( !( timeStep > 0.0f ) )
		return RD_ERR_PARAM;
	b3WorldTransform t = { { x, y, z }, b3Quat_identity };
	b3Body_SetTargetTransform( w->grabBody, t, timeStep, true );
	return 0;
}

EMSCRIPTEN_KEEPALIVE int rd_grab_tune( rdWorld* w, float hertz, float damping, float maxForce )
{
	if ( w == NULL || !w->hasGrab )
		return RD_ERR_STATE;
	const float v[3] = { hertz, damping, maxForce };
	if ( !allFinite( v, 3 ) )
		return RD_ERR_NONFINITE;
	if ( hertz < 0.0f || damping < 0.0f || maxForce < 0.0f )
		return RD_ERR_PARAM;
	b3MotorJoint_SetLinearHertz( w->grabJoint, hertz );
	b3MotorJoint_SetLinearDampingRatio( w->grabJoint, damping );
	b3MotorJoint_SetMaxSpringForce( w->grabJoint, maxForce );
	return 0;
}

// Magnitude of the grab joint's constraint force (N); 0 without a grab.
EMSCRIPTEN_KEEPALIVE float rd_grab_force( const rdWorld* w )
{
	if ( w == NULL || !w->hasGrab )
		return 0.0f;
	b3Vec3 f = b3Joint_GetConstraintForce( w->grabJoint );
	return sqrtf( f.x * f.x + f.y * f.y + f.z * f.z );
}

EMSCRIPTEN_KEEPALIVE void rd_release( rdWorld* w )
{
	if ( w == NULL || !w->hasGrab )
		return;
	b3DestroyJoint( w->grabJoint, true );
	b3DestroyBody( w->grabBody );
	w->hasGrab = 0;
}

// Support pin: a kinematic anchor + motor joint (linear and angular springs with caps) to a body.
// frame: 7 floats; params: linHertz, angHertz, damping, maxForce, maxTorque. Returns the pin slot (freed by
// rd_unpin, or with the pinned body).
EMSCRIPTEN_KEEPALIVE int rd_pin( rdWorld* w, int body, const float* frame, const float* params )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	int slot = -1;
	for ( int p = 0; p < RD_MAX_PINS && slot < 0; ++p )
	{
		if ( !w->pinValid[p] )
			slot = p;
	}
	if ( slot < 0 )
		return RD_ERR_FULL;
	if ( !bodyOk( w, body ) )
		return RD_ERR_INDEX;
	b3Transform t;
	int err = readFrame( frame, &t );
	if ( err != 0 )
		return err;
	if ( !allFinite( params, 5 ) )
		return RD_ERR_NONFINITE;
	for ( int i = 0; i < 5; ++i )
	{
		if ( params[i] < 0.0f )
			return RD_ERR_PARAM;
	}
	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = b3_kinematicBody;
	bd.position = t.p;
	bd.rotation = t.q;
	bd.enableSleep = false;
	w->pinBody[slot] = b3CreateBody( w->id, &bd );
	b3MotorJointDef jd = b3DefaultMotorJointDef();
	jd.base.bodyIdA = w->pinBody[slot];
	jd.base.bodyIdB = w->bodies[body];
	jd.linearHertz = params[0];
	jd.angularHertz = params[1];
	jd.linearDampingRatio = params[2];
	jd.angularDampingRatio = params[2];
	jd.maxSpringForce = params[3];
	jd.maxSpringTorque = params[4];
	w->pinJoint[slot] = b3CreateMotorJoint( w->id, &jd );
	w->pinValid[slot] = 1;
	return slot;
}

// Removes a pin (its anchor and joint); its slot is reused.
EMSCRIPTEN_KEEPALIVE int rd_unpin( rdWorld* w, int pin )
{
	if ( w == NULL || pin < 0 || pin >= RD_MAX_PINS || !w->pinValid[pin] )
		return RD_ERR_INDEX;
	b3DestroyJoint( w->pinJoint[pin], true );
	b3DestroyBody( w->pinBody[pin] );
	w->pinValid[pin] = 0;
	return 0;
}

// Moves a pin anchor (frame: 7 floats) over timeStep and sets its caps (0 disables the pin's springs).
EMSCRIPTEN_KEEPALIVE int rd_pin_update( rdWorld* w, int pin, const float* frame, float timeStep, float maxForce, float maxTorque )
{
	if ( w == NULL || pin < 0 || pin >= RD_MAX_PINS || !w->pinValid[pin] )
		return RD_ERR_INDEX;
	b3Transform t;
	int err = readFrame( frame, &t );
	if ( err != 0 )
		return err;
	const float v[3] = { timeStep, maxForce, maxTorque };
	if ( !allFinite( v, 3 ) )
		return RD_ERR_NONFINITE;
	if ( !( timeStep > 0.0f ) || maxForce < 0.0f || maxTorque < 0.0f )
		return RD_ERR_PARAM;
	b3WorldTransform target = { t.p, t.q };
	b3Body_SetTargetTransform( w->pinBody[pin], target, timeStep, maxForce > 0.0f || maxTorque > 0.0f );
	b3MotorJoint_SetMaxSpringForce( w->pinJoint[pin], maxForce );
	b3MotorJoint_SetMaxSpringTorque( w->pinJoint[pin], maxTorque );
	return 0;
}

// Closest ray hit against ragdoll bodies. ray: origin xyz, translation xyz. out: point(3), normal(3), fraction.
// Returns the body index, -1 without a hit, or an error code below -1.
EMSCRIPTEN_KEEPALIVE int rd_raycast( const rdWorld* w, const float* ray, float* out )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( !allFinite( ray, 6 ) )
		return RD_ERR_NONFINITE;
	b3QueryFilter filter = b3DefaultQueryFilter();
	filter.maskBits = RD_CATEGORY_RAGDOLL;
	b3RayResult r = b3World_CastRayClosest( w->id, ( b3Vec3 ){ ray[0], ray[1], ray[2] }, ( b3Vec3 ){ ray[3], ray[4], ray[5] }, filter );
	if ( !r.hit )
		return -1;
	intptr_t tag = (intptr_t)b3Body_GetUserData( b3Shape_GetBody( r.shapeId ) );
	if ( tag <= 0 || tag > w->bodyCount )
		return -1;
	out[0] = r.point.x;
	out[1] = r.point.y;
	out[2] = r.point.z;
	out[3] = r.normal.x;
	out[4] = r.normal.y;
	out[5] = r.normal.z;
	out[6] = r.fraction;
	return (int)tag - 1;
}

// ================================================================================================
// Persistent scenes and rigid bodies (props, scene colliders). Section owned by the shared-scene work:
// contiguous reservations, generic bodies with box/capsule/sphere/hull shapes, collision filters,
// continuous collision (bullets) and sleep control/queries. Same boundary contract as above.
// ================================================================================================

#define RD_SHAPE_BOX 1
#define RD_SHAPE_CAPSULE 2
#define RD_SHAPE_SPHERE 3
#define RD_SHAPE_HULL 4

// Largest coordinate or size accepted for shapes and bodies (m): far beyond any scene, well inside float precision.
#define RD_MAX_EXTENT 1.0e4f

// Start of the first free run of n slots in a table of size cap whose slot i is free when free(i).
static int freeRun( int cap, int n, const unsigned char* used )
{
	int run = 0;
	for ( int i = 0; i < cap; ++i )
	{
		run = used[i] ? 0 : run + 1;
		if ( run == n )
			return i - n + 1;
	}
	return RD_ERR_FULL;
}

// Moves the body cursor to the first run of n free slots, so the next n bodies added get contiguous indices.
// Returns the run's first index, or RD_ERR_FULL.
EMSCRIPTEN_KEEPALIVE int rd_reserve_bodies( rdWorld* w, int n )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( n < 1 || n > RD_MAX_BODIES )
		return RD_ERR_PARAM;
	int first = freeRun( RD_MAX_BODIES, n, w->bodyValid );
	if ( first >= 0 )
		w->bodyCursor = first;
	return first;
}

// The same for joints (a ragdoll's joints are driven as one contiguous range).
EMSCRIPTEN_KEEPALIVE int rd_reserve_joints( rdWorld* w, int n )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( n < 1 || n > RD_MAX_JOINTS )
		return RD_ERR_PARAM;
	int first = freeRun( RD_MAX_JOINTS, n, w->jointKind );
	if ( first >= 0 )
		w->jointCursor = first;
	return first;
}

static int withinExtent( const float* v, int n )
{
	for ( int i = 0; i < n; ++i )
	{
		if ( !( fabsf( v[i] ) <= RD_MAX_EXTENT ) )
			return 0;
	}
	return 1;
}

// A body without shapes (add them with rd_add_shape). type: 0 static, 1 kinematic, 2 dynamic. frame: 7 floats.
// params: linearDamping, angularDamping, gravityScale, sleepThreshold (m/s; <= 0 keeps Box3D's), bullet (continuous
// collision against dynamic and kinematic bodies too; static ones always), enableSleep.
EMSCRIPTEN_KEEPALIVE int rd_add_body( rdWorld* w, const float* frame, const float* params, int type )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( freeBodySlot( w ) < 0 )
		return RD_ERR_FULL;
	b3Transform t;
	int err = readFrame( frame, &t );
	if ( err != 0 )
		return err;
	if ( !allFinite( params, 6 ) )
		return RD_ERR_NONFINITE;
	if ( type < 0 || type > 2 || !withinExtent( frame, 3 ) || params[0] < 0.0f || params[1] < 0.0f || !( fabsf( params[2] ) <= 100.0f ) )
		return RD_ERR_PARAM;
	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = type == 0 ? b3_staticBody : type == 1 ? b3_kinematicBody : b3_dynamicBody;
	bd.position = t.p;
	bd.rotation = t.q;
	bd.linearDamping = params[0];
	bd.angularDamping = params[1];
	bd.gravityScale = params[2];
	if ( params[3] > 0.0f )
		bd.sleepThreshold = params[3];
	bd.isBullet = params[4] != 0.0f;
	bd.enableSleep = params[5] != 0.0f;
	return addBody( w, b3CreateBody( w->id, &bd ) );
}

// Adds a shape to a body. kind and geom (body-local):
//   RD_SHAPE_BOX     10 floats: centre xyz, rotation xyzw, half extents xyz
//   RD_SHAPE_CAPSULE  7 floats: c1 xyz, c2 xyz, radius
//   RD_SHAPE_SPHERE   4 floats: centre xyz, radius
//   RD_SHAPE_HULL     3 x count floats: points (4 <= count <= 1024; the convex hull of at most 32 vertices)
// material: density (kg/m^3; > 0 on a dynamic body), friction, restitution (0..1), rollingResistance.
// category, mask: collision filter bits. Returns 0 or an error (RD_ERR_PARAM for a degenerate hull).
EMSCRIPTEN_KEEPALIVE int rd_add_shape( rdWorld* w, int body, int kind, const float* geom, int count, const float* material, int category, int mask )
{
	if ( !bodyOk( w, body ) )
		return RD_ERR_INDEX;
	if ( !allFinite( material, 4 ) )
		return RD_ERR_NONFINITE;
	float density = material[0], friction = material[1], restitution = material[2], rolling = material[3];
	b3BodyId id = w->bodies[body];
	if ( density < 0.0f || ( density == 0.0f && b3Body_GetType( id ) == b3_dynamicBody ) || !( density <= 1.0e5f ) || friction < 0.0f ||
		 restitution < 0.0f || restitution > 1.0f || rolling < 0.0f )
		return RD_ERR_PARAM;
	b3ShapeDef sd = b3DefaultShapeDef();
	sd.density = density;
	sd.baseMaterial.friction = friction;
	sd.baseMaterial.restitution = restitution;
	sd.baseMaterial.rollingResistance = rolling;
	sd.filter.categoryBits = (uint64_t)(uint32_t)category;
	sd.filter.maskBits = (uint64_t)(uint32_t)mask;
	b3ShapeId shape = b3_nullShapeId;
	if ( kind == RD_SHAPE_BOX )
	{
		if ( count != 1 )
			return RD_ERR_PARAM;
		b3Transform t;
		int err = readFrame( geom, &t );
		if ( err == 0 && !allFinite( geom + 7, 3 ) )
			err = RD_ERR_NONFINITE;
		if ( err != 0 )
			return err;
		if ( !withinExtent( geom, 3 ) || !( geom[7] > 0.0f && geom[8] > 0.0f && geom[9] > 0.0f ) || !withinExtent( geom + 7, 3 ) )
			return RD_ERR_PARAM;
		b3BoxHull box = b3MakeTransformedBoxHull( geom[7], geom[8], geom[9], t );
		shape = b3CreateHullShape( id, &sd, &box.base );
	}
	else if ( kind == RD_SHAPE_CAPSULE || kind == RD_SHAPE_SPHERE )
	{
		int n = kind == RD_SHAPE_CAPSULE ? 7 : 4;
		if ( count != 1 )
			return RD_ERR_PARAM;
		if ( !allFinite( geom, n ) )
			return RD_ERR_NONFINITE;
		float radius = geom[n - 1];
		if ( !withinExtent( geom, n ) || !( radius > 0.0f ) )
			return RD_ERR_PARAM;
		if ( kind == RD_SHAPE_CAPSULE )
		{
			b3Capsule cap = { { geom[0], geom[1], geom[2] }, { geom[3], geom[4], geom[5] }, radius };
			shape = b3CreateCapsuleShape( id, &sd, &cap );
		}
		else
		{
			b3Sphere sphere = { { geom[0], geom[1], geom[2] }, radius };
			shape = b3CreateSphereShape( id, &sd, &sphere );
		}
	}
	else if ( kind == RD_SHAPE_HULL )
	{
		enum { MAX_POINTS = 1024 };
		if ( count < 4 || count > MAX_POINTS )
			return RD_ERR_PARAM;
		if ( !allFinite( geom, 3 * count ) )
			return RD_ERR_NONFINITE;
		if ( !withinExtent( geom, 3 * count ) )
			return RD_ERR_PARAM;
		static b3Vec3 points[MAX_POINTS];
		for ( int i = 0; i < count; ++i )
			points[i] = ( b3Vec3 ){ geom[3 * i], geom[3 * i + 1], geom[3 * i + 2] };
		// The world's hull database copies it; the temporary is freed here.
		b3HullData* hull = b3CreateHull( points, count, 32 );
		if ( hull == NULL )
			return RD_ERR_PARAM;
		shape = b3CreateHullShape( id, &sd, hull );
		b3DestroyHull( hull );
	}
	else
	{
		return RD_ERR_PARAM;
	}
	return B3_IS_NULL( shape ) ? RD_ERR_STATE : 0;
}

// Collision filter of every shape of bodies [first, first + count). Validated first.
EMSCRIPTEN_KEEPALIVE int rd_set_filter( rdWorld* w, int first, int count, int category, int mask )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
	{
		if ( !w->bodyValid[i] )
			return RD_ERR_INDEX;
	}
	b3Filter filter = b3DefaultShapeDef().filter;
	filter.categoryBits = (uint64_t)(uint32_t)category;
	filter.maskBits = (uint64_t)(uint32_t)mask;
	for ( int i = first; i < first + count; ++i )
	{
		b3ShapeId shapes[8];
		int n = b3Body_GetShapes( w->bodies[i], shapes, 8 );
		for ( int k = 0; k < n; ++k )
			b3Shape_SetFilter( shapes[k], filter, true );
	}
	return 0;
}

// Puts bodies [first, first + count) into the simulation (enabled != 0: their shapes join the broad-phase where their
// transforms are now, joints whose two bodies are enabled join the solver) or takes them out of it (Box3D's
// b3Body_Enable / b3Body_Disable, in index order). Validated first.
EMSCRIPTEN_KEEPALIVE int rd_set_enabled( rdWorld* w, int first, int count, int enabled )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
	{
		if ( !w->bodyValid[i] )
			return RD_ERR_INDEX;
	}
	for ( int i = first; i < first + count; ++i )
	{
		if ( enabled != 0 )
			b3Body_Enable( w->bodies[i] );
		else
			b3Body_Disable( w->bodies[i] );
	}
	return 0;
}

// Whether bodies [first, first + count) may sleep (a body that may not keeps its island awake). Validated first.
EMSCRIPTEN_KEEPALIVE int rd_set_sleep_enabled( rdWorld* w, int first, int count, int enabled )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
	{
		if ( !w->bodyValid[i] )
			return RD_ERR_INDEX;
	}
	for ( int i = first; i < first + count; ++i )
		b3Body_EnableSleep( w->bodies[i], enabled != 0 );
	return 0;
}

// Wakes (awake != 0) or puts to sleep a body (and its island).
EMSCRIPTEN_KEEPALIVE int rd_set_awake( rdWorld* w, int body, int awake )
{
	if ( !bodyOk( w, body ) )
		return RD_ERR_INDEX;
	b3Body_SetAwake( w->bodies[body], awake != 0 );
	return 0;
}

// Awake state of bodies [first, first + count) into out (1 awake, 0 asleep or static, -1 free slot).
// Returns the number awake.
EMSCRIPTEN_KEEPALIVE int rd_awake_states( const rdWorld* w, int first, int count, float* out )
{
	if ( w == NULL || first < 0 || count < 0 || first + count > w->bodyCount )
		return RD_ERR_INDEX;
	int awake = 0;
	for ( int i = 0; i < count; ++i )
	{
		if ( !w->bodyValid[first + i] )
		{
			out[i] = -1.0f;
			continue;
		}
		int a = b3Body_IsAwake( w->bodies[first + i] ) ? 1 : 0;
		out[i] = (float)a;
		awake += a;
	}
	return awake;
}

// Sets a dynamic body's mass (kg), keeping its centre of mass and scaling its inertia with it: a prop gets
// its real mass whatever volume its collision hull has.
EMSCRIPTEN_KEEPALIVE int rd_set_mass( rdWorld* w, int body, float mass )
{
	if ( !bodyOk( w, body ) )
		return RD_ERR_INDEX;
	if ( !finiteScalar( mass ) )
		return RD_ERR_NONFINITE;
	b3BodyId id = w->bodies[body];
	if ( !( mass > 0.0f ) || !( mass <= 1.0e6f ) || b3Body_GetType( id ) != b3_dynamicBody )
		return RD_ERR_PARAM;
	b3MassData md = b3Body_GetMassData( id );
	if ( !( md.mass > 0.0f ) )
		return RD_ERR_STATE;
	float k = mass / md.mass;
	md.mass = mass;
	md.inertia.cx = b3MulSV( k, md.inertia.cx );
	md.inertia.cy = b3MulSV( k, md.inertia.cy );
	md.inertia.cz = b3MulSV( k, md.inertia.cz );
	b3Body_SetMassData( id, md );
	return 0;
}

// ================================================================================================
// Sphere contacts (spring-world collision). Section owner: springworld.
//
// rd_sphere_query answers, for a batch of spheres (spring bone tails), which world shapes lie near each one,
// in a form the caller can collide against exactly and cheaply many times while it solves. One call per frame
// per avatar: a single broad-phase AABB query over the union of all spheres collects the candidate shapes once,
// then each sphere is tested against those candidates only.
//
// Input (RD_SQ_SPHERE_FLOATS per sphere): centre xyz, hit radius, reach, ignore mask.
// * reach (>= hit radius): shapes whose surface lies within this distance of the centre are reported (the hit
//   radius plus the motion the caller allows before its next query).
// * ignore mask: bit k set skips the bodies with index ignoreFirst + k (k < 24; a float holding an integer in
//   [0, 2^24)), e.g. the ragdoll capsules a hair chain is rooted in.
// Output:
// * entries, 1 + RD_SQ_ENTRY_FLOATS * maxEntries floats per sphere: the entry count, then per entry
//   [kind, a, b, c, d], closest shape first (by the centre's signed distance to its surface):
//   - RD_SQ_ENTRY_SHAPE: a = index into the shape table; the caller computes the contact itself;
//   - RD_SQ_ENTRY_PLANE: unit normal (a b c) and offset d of a separating plane n.x = d (hulls other than
//     boxes): the shape lies on its far side, n.x >= d + radius keeps a sphere out. From an outside centre it is
//     the tangent plane at the closest point (GJK); from an inside centre the face of least penetration.
// * shapes, RD_SQ_SHAPE_FLOATS per shape referenced: kind, the body's world position xyz and rotation xyzw,
//   then body-local geometry: sphere (centre xyz, radius), capsule (centre1 xyz, centre2 xyz, radius), box
//   (centre xyz, half extents xyz; a hull whose six faces are the body axes).
// Mesh, height field and compound shapes are not reported.
// Returns the number of shapes in the table, or an error: RD_ERR_PARAM (count, maxEntries, radii, reach,
// mask, ignoreFirst), RD_ERR_NONFINITE, RD_ERR_FULL (more than RD_SQ_MAX_CANDIDATES shapes near the batch).
// Everything is validated before any query; the outputs are written only on success.
// ================================================================================================

#define RD_SQ_SPHERE_FLOATS 6
#define RD_SQ_ENTRY_FLOATS 5
#define RD_SQ_SHAPE_FLOATS 16
#define RD_SQ_MAX_SPHERES 4096
#define RD_SQ_MAX_ENTRIES 8
#define RD_SQ_MAX_CANDIDATES 256
#define RD_SQ_MAX_REACH 100.0f
#define RD_SQ_IGNORE_BITS 24
#define RD_SQ_ENTRY_SHAPE 1
#define RD_SQ_ENTRY_PLANE 2
#define RD_SQ_SHAPE_SPHERE 1
#define RD_SQ_SHAPE_CAPSULE 2
#define RD_SQ_SHAPE_BOX 3
// A centre within this distance of a hull's surface takes the face plane (the GJK normal degenerates).
#define RD_SQ_SURFACE_EPSILON 1.0e-4f

typedef struct rdSqCandidate
{
	b3ShapeId shape;
	b3ShapeType type;
	b3AABB aabb;
	b3WorldTransform transform;
	int body;		 // body table index, or -1 for a body the shim did not tag
	int box;		 // a hull whose faces are the body axes
	b3Vec3 boxCentre; // body-local, when box
	b3Vec3 boxHalf;
	int table;		 // index in the output shape table, or -1 before its first reference
} rdSqCandidate;

typedef struct rdSqCollect
{
	rdWorld* w;
	rdSqCandidate items[RD_SQ_MAX_CANDIDATES];
	int count;
	int overflow;
} rdSqCollect;

static rdSqCollect rdSqScratch;

// A hull with six faces whose normals are the local axes is a box: its centre and half extents.
static int rdSqBoxOf( const b3HullData* hull, b3Vec3* centre, b3Vec3* half )
{
	if ( hull->faceCount != 6 )
		return 0;
	const b3Plane* planes = b3GetHullPlanes( hull );
	float hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX }, lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
	int seen = 0;
	for ( int i = 0; i < 6; ++i )
	{
		const float n[3] = { planes[i].normal.x, planes[i].normal.y, planes[i].normal.z };
		int axis = -1;
		for ( int k = 0; k < 3; ++k )
		{
			if ( fabsf( n[k] ) > 1.0f - 1.0e-5f )
				axis = k;
		}
		if ( axis < 0 )
			return 0;
		if ( n[axis] > 0.0f )
			hi[axis] = planes[i].offset;
		else
			lo[axis] = -planes[i].offset;
		seen |= 1 << ( 2 * axis + ( n[axis] > 0.0f ) );
	}
	if ( seen != 63 )
		return 0;
	*centre = ( b3Vec3 ){ 0.5f * ( hi[0] + lo[0] ), 0.5f * ( hi[1] + lo[1] ), 0.5f * ( hi[2] + lo[2] ) };
	*half = ( b3Vec3 ){ 0.5f * ( hi[0] - lo[0] ), 0.5f * ( hi[1] - lo[1] ), 0.5f * ( hi[2] - lo[2] ) };
	return half->x > 0.0f && half->y > 0.0f && half->z > 0.0f;
}

static bool rdSqCollectShape( b3ShapeId shapeId, void* context )
{
	rdSqCollect* c = (rdSqCollect*)context;
	b3ShapeType type = b3Shape_GetType( shapeId );
	if ( type != b3_sphereShape && type != b3_capsuleShape && type != b3_hullShape )
		return true;
	if ( c->count >= RD_SQ_MAX_CANDIDATES )
	{
		c->overflow = 1;
		return false;
	}
	b3BodyId bodyId = b3Shape_GetBody( shapeId );
	intptr_t tag = (intptr_t)b3Body_GetUserData( bodyId );
	rdSqCandidate* item = c->items + c->count++;
	item->shape = shapeId;
	item->type = type;
	item->aabb = b3Shape_GetAABB( shapeId );
	item->transform = b3Body_GetTransform( bodyId );
	item->body = tag > 0 && tag <= c->w->bodyCount ? (int)tag - 1 : -1;
	item->box = type == b3_hullShape && rdSqBoxOf( b3Shape_GetHull( shapeId ), &item->boxCentre, &item->boxHalf );
	item->table = -1;
	return true;
}

// Plane of a sphere of radius r around the world point core (the closest core point of a sphere or capsule).
static float rdSqRoundPlane( b3Vec3 c, b3Vec3 core, float r, b3Vec3* n, float* d )
{
	b3Vec3 v = b3Sub( c, core );
	float dist = b3Length( v );
	// On the core (a centre exactly on the axis): any direction separates; up is as good as any.
	*n = dist > 1.0e-6f ? b3MulSV( 1.0f / dist, v ) : ( b3Vec3 ){ 0.0f, 1.0f, 0.0f };
	*d = b3Dot( *n, core ) + r;
	return dist - r;
}

// Signed distance of c from the candidate's surface, and a separating plane (boxes: the distance only; their entries
// are shape references the caller evaluates).
static void rdSqPlane( const rdSqCandidate* item, b3Vec3 c, b3Vec3* n, float* d, float* sep )
{
	b3WorldTransform t = item->transform;
	if ( item->type == b3_sphereShape )
	{
		b3Sphere s = b3Shape_GetSphere( item->shape );
		*sep = rdSqRoundPlane( c, b3TransformWorldPoint( t, s.center ), s.radius, n, d );
		return;
	}
	if ( item->type == b3_capsuleShape )
	{
		b3Capsule cap = b3Shape_GetCapsule( item->shape );
		b3Vec3 a = b3TransformWorldPoint( t, cap.center1 );
		b3Vec3 b = b3TransformWorldPoint( t, cap.center2 );
		b3Vec3 ab = b3Sub( b, a );
		float len2 = b3Dot( ab, ab );
		float s = len2 > 0.0f ? b3ClampFloat( b3Dot( b3Sub( c, a ), ab ) / len2, 0.0f, 1.0f ) : 0.0f;
		*sep = rdSqRoundPlane( c, b3MulAdd( a, s, ab ), cap.radius, n, d );
		return;
	}
	b3Vec3 local = b3InvTransformWorldPoint( t, c );
	if ( item->box )
	{
		// A box needs no GJK: the distance from its centre and half extents (the entry is a shape reference; only
		// the separation orders it, the plane is the caller's).
		b3Vec3 q = b3Sub( local, item->boxCentre );
		b3Vec3 e = { fabsf( q.x ) - item->boxHalf.x, fabsf( q.y ) - item->boxHalf.y, fabsf( q.z ) - item->boxHalf.z };
		b3Vec3 outside = { e.x > 0.0f ? e.x : 0.0f, e.y > 0.0f ? e.y : 0.0f, e.z > 0.0f ? e.z : 0.0f };
		float inside = e.x > e.y ? ( e.x > e.z ? e.x : e.z ) : ( e.y > e.z ? e.y : e.z );
		*sep = b3Length( outside ) + ( inside < 0.0f ? inside : 0.0f );
		*n = ( b3Vec3 ){ 0.0f, 1.0f, 0.0f };
		*d = 0.0f;
		return;
	}
	const b3HullData* hull = b3Shape_GetHull( item->shape );
	const b3Plane* planes = b3GetHullPlanes( hull );
	int best = 0;
	float bestSep = -FLT_MAX;
	for ( int i = 0; i < hull->faceCount; ++i )
	{
		float s = b3Dot( planes[i].normal, local ) - planes[i].offset;
		if ( s > bestSep )
		{
			bestSep = s;
			best = i;
		}
	}
	if ( bestSep > RD_SQ_SURFACE_EPSILON )
	{
		b3DistanceInput input;
		input.proxyA = ( b3ShapeProxy ){ b3GetHullPoints( hull ), hull->vertexCount, 0.0f };
		input.proxyB = ( b3ShapeProxy ){ &local, 1, 0.0f };
		input.transform = b3Transform_identity;
		input.useRadii = false;
		b3SimplexCache cache = { 0 };
		b3DistanceOutput out = b3ShapeDistance( &input, &cache, NULL, 0 );
		if ( out.distance > RD_SQ_SURFACE_EPSILON )
		{
			b3Vec3 nl = b3MulSV( 1.0f / out.distance, b3Sub( local, out.pointA ) );
			*n = b3RotateVector( t.q, nl );
			*d = b3Dot( *n, b3TransformWorldPoint( t, out.pointA ) );
			*sep = out.distance;
			return;
		}
	}
	// Inside or on the surface: the face of least penetration.
	*n = b3RotateVector( t.q, planes[best].normal );
	*d = planes[best].offset + b3Dot( *n, t.p );
	*sep = bestSep;
}

// Writes the candidate's table record (once) and returns its index.
static int rdSqTable( rdSqCandidate* item, float* shapes, int* tableCount )
{
	if ( item->table >= 0 )
		return item->table;
	item->table = ( *tableCount )++;
	float* o = shapes + RD_SQ_SHAPE_FLOATS * item->table;
	for ( int i = 0; i < RD_SQ_SHAPE_FLOATS; ++i )
		o[i] = 0.0f;
	b3WorldTransform t = item->transform;
	o[1] = t.p.x;
	o[2] = t.p.y;
	o[3] = t.p.z;
	o[4] = t.q.v.x;
	o[5] = t.q.v.y;
	o[6] = t.q.v.z;
	o[7] = t.q.s;
	if ( item->type == b3_sphereShape )
	{
		b3Sphere s = b3Shape_GetSphere( item->shape );
		o[0] = RD_SQ_SHAPE_SPHERE;
		o[8] = s.center.x;
		o[9] = s.center.y;
		o[10] = s.center.z;
		o[11] = s.radius;
	}
	else if ( item->type == b3_capsuleShape )
	{
		b3Capsule cap = b3Shape_GetCapsule( item->shape );
		o[0] = RD_SQ_SHAPE_CAPSULE;
		o[8] = cap.center1.x;
		o[9] = cap.center1.y;
		o[10] = cap.center1.z;
		o[11] = cap.center2.x;
		o[12] = cap.center2.y;
		o[13] = cap.center2.z;
		o[14] = cap.radius;
	}
	else
	{
		o[0] = RD_SQ_SHAPE_BOX;
		o[8] = item->boxCentre.x;
		o[9] = item->boxCentre.y;
		o[10] = item->boxCentre.z;
		o[11] = item->boxHalf.x;
		o[12] = item->boxHalf.y;
		o[13] = item->boxHalf.z;
	}
	return item->table;
}

EMSCRIPTEN_KEEPALIVE int rd_sphere_query( rdWorld* w, int count, const float* spheres, int maxEntries, int categoryBits, int maskBits,
										  int ignoreFirst, float* entries, float* shapes )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( count < 0 || count > RD_SQ_MAX_SPHERES || maxEntries < 1 || maxEntries > RD_SQ_MAX_ENTRIES || ignoreFirst < 0 )
		return RD_ERR_PARAM;
	if ( count == 0 )
		return 0;
	if ( !allFinite( spheres, RD_SQ_SPHERE_FLOATS * count ) )
		return RD_ERR_NONFINITE;
	b3AABB box = { { FLT_MAX, FLT_MAX, FLT_MAX }, { -FLT_MAX, -FLT_MAX, -FLT_MAX } };
	for ( int i = 0; i < count; ++i )
	{
		const float* s = spheres + RD_SQ_SPHERE_FLOATS * i;
		float hit = s[3], reach = s[4], mask = s[5];
		if ( !( hit >= 0.0f ) || !( reach >= hit ) || reach > RD_SQ_MAX_REACH )
			return RD_ERR_PARAM;
		if ( !( mask >= 0.0f ) || mask >= (float)( 1 << RD_SQ_IGNORE_BITS ) || mask != floorf( mask ) )
			return RD_ERR_PARAM;
		box.lowerBound = b3Min( box.lowerBound, ( b3Vec3 ){ s[0] - reach, s[1] - reach, s[2] - reach } );
		box.upperBound = b3Max( box.upperBound, ( b3Vec3 ){ s[0] + reach, s[1] + reach, s[2] + reach } );
	}

	rdSqCollect* c = &rdSqScratch;
	c->w = w;
	c->count = 0;
	c->overflow = 0;
	b3QueryFilter filter = b3DefaultQueryFilter();
	filter.categoryBits = (uint32_t)categoryBits;
	filter.maskBits = (uint32_t)maskBits;
	b3World_OverlapAABB( w->id, box, filter, rdSqCollectShape, c );
	if ( c->overflow )
		return RD_ERR_FULL;

	int stride = 1 + RD_SQ_ENTRY_FLOATS * maxEntries;
	int tableCount = 0;
	for ( int i = 0; i < count; ++i )
	{
		const float* s = spheres + RD_SQ_SPHERE_FLOATS * i;
		b3Vec3 centre = { s[0], s[1], s[2] };
		float reach = s[4];
		uint32_t ignore = (uint32_t)s[5];
		float* o = entries + stride * i;
		float seps[RD_SQ_MAX_ENTRIES];
		int n = 0;
		for ( int k = 0; k < c->count; ++k )
		{
			const rdSqCandidate* item = c->items + k;
			int bit = item->body - ignoreFirst;
			if ( item->body >= 0 && bit >= 0 && bit < RD_SQ_IGNORE_BITS && ( ignore >> bit ) & 1u )
				continue;
			if ( centre.x + reach < item->aabb.lowerBound.x || centre.x - reach > item->aabb.upperBound.x ||
				 centre.y + reach < item->aabb.lowerBound.y || centre.y - reach > item->aabb.upperBound.y ||
				 centre.z + reach < item->aabb.lowerBound.z || centre.z - reach > item->aabb.upperBound.z )
				continue;
			b3Vec3 normal;
			float d, sep;
			rdSqPlane( item, centre, &normal, &d, &sep );
			if ( sep > reach )
				continue;
			// Insert by separation, keeping the maxEntries closest.
			int at = n < maxEntries ? n : maxEntries - 1;
			if ( n == maxEntries && sep >= seps[at] )
				continue;
			while ( at > 0 && seps[at - 1] > sep )
			{
				seps[at] = seps[at - 1];
				for ( int f = 0; f < RD_SQ_ENTRY_FLOATS; ++f )
					o[1 + RD_SQ_ENTRY_FLOATS * at + f] = o[1 + RD_SQ_ENTRY_FLOATS * ( at - 1 ) + f];
				--at;
			}
			seps[at] = sep;
			float* e = o + 1 + RD_SQ_ENTRY_FLOATS * at;
			if ( item->type == b3_hullShape && !item->box )
			{
				e[0] = RD_SQ_ENTRY_PLANE;
				e[1] = normal.x;
				e[2] = normal.y;
				e[3] = normal.z;
				e[4] = d;
			}
			else
			{
				e[0] = RD_SQ_ENTRY_SHAPE;
				e[1] = (float)k; // candidate index until the table is written below
				e[2] = e[3] = e[4] = 0.0f;
			}
			if ( n < maxEntries )
				++n;
		}
		o[0] = (float)n;
	}
	// Shape table: the candidates referenced, in first-reference order; entries switch to table indices.
	for ( int i = 0; i < count; ++i )
	{
		float* o = entries + stride * i;
		int n = (int)o[0];
		for ( int k = 0; k < n; ++k )
		{
			float* e = o + 1 + RD_SQ_ENTRY_FLOATS * k;
			if ( e[0] == RD_SQ_ENTRY_SHAPE )
				e[1] = (float)rdSqTable( c->items + (int)e[1], shapes, &tableCount );
		}
	}
	return tableCount;
}

// ================================================================================================
// Chains (springbox): articulated secondary-motion chains (hair, skirts, tails) in a world.
//
// A chain set owns its own body and joint tables (sized at creation, independent of RD_MAX_BODIES) and
// an I/O buffer in WASM memory that the binding reads and writes directly, so a step crosses the boundary
// once to track the drivers and once to read the links back. Bodies are of two kinds:
// * drivers: kinematic, never sleeping; either bare anchors (a chain root's parent bone) or capsule
//   colliders (body proxies, authored colliders); moved with rd_chains_track;
// * links: dynamic capsules, each joined to its parent body (driver or link) by a spherical joint with a
//   cone and twist limit and a spring toward the rest pose (the joint frames are built so that the rest
//   pose is the identity relative rotation).
// Pairs are soft distance joints between links (lateral skirt-panel constraints) or filter joints between a link
// and a body of the world's table (rd_chains_ignore).
// Filter bits are per shape (category, mask; 32 bits used). Inputs are validated as elsewhere in this file.
//
// Anchored contacts: a link turns about its joint anchor, which its parent holds. When a shape covers that anchor
// (the posed body has moved a collider over the joint: a thigh over a skirt panel's root when seated, a chest
// collider over an accessory's root in a fall), no rotation of the link can separate them and the contact only
// fights the joint (stretch, spin). Tunnelled contacts: a body collider that moves further in one step than Box3D's
// speculative margin (2 cm; an arm swinging through a ponytail, a ponytail swinging into the hips) is found deep
// inside a link, with the link's axis inside it: pushing it out at contact speed flings the chain. The world's
// pre-solve callback (installed by the first chain set) disables such contacts for the step: a link shape's contact
// is skipped while its anchor lies inside the other shape or within RD_CHAIN_ANCHOR_SLOP of its surface, or (other
// shape a capsule or sphere) while the link's core segment is inside it and the two move at a tunnelling speed
// relative to each other (RD_CHAIN_TUNNEL_SPEED). The link then passes through and is pushed out once shallow or
// slow; other contacts are resolved as usual. Static shapes keep Box3D's continuous collision.
// ================================================================================================

#define RD_CHAIN_IO_FLOATS 13
#define RD_CHAIN_IO_MIN_SLOTS 4
// Box3D's linear slop: contacts are allowed to overlap this much.
#define RD_CHAIN_ANCHOR_SLOP 0.005f

struct rdChains;
typedef struct rdChainRef
{
	struct rdChains* set;
	int index;
} rdChainRef;

typedef struct rdChains
{
	rdWorld* world;
	int capacity;
	int count;
	b3BodyId* bodies;
	unsigned char* isLink;
	int* parent;
	b3JointId* joints;
	float* force;
	int forceCount;
	int pairCapacity;
	int pairCount;
	b3JointId* pairs;
	float* io;
	// Per body: the joint anchor in the parent body (links), and the link shape's user data.
	float* anchor;
	rdChainRef* refs;
	// Per body: its capsule shape (null for bare anchors), its collider slot (drivers with a shape, < 64; else -1), and
	// (links) the collider slots it ignores (rd_chains_ignore_own), for rd_chains_project.
	b3ShapeId* shapes;
	int* slot;
	uint64_t* ignoreSlots;
	// (links) collider slots it met at build already overlapping (rest contact): left to the soft contact.
	uint64_t* softSlots;
	int slotCount;
	// (colliders) their world shapes, read once per rd_chains_project (chainReadColliders).
	struct chainRound* round;
	// Its shapes (links and colliders) enable soft contact: they meet each other with the world's soft contact tuning.
	bool softContact;
} rdChains;

static bool chainRoundShape( b3ShapeId shape, b3Vec3* a, b3Vec3* b, float* radius );

// A collider's world core segment [a, b] and radius (round: a capsule or sphere; other shapes are not projected from),
// its filter, and a sphere around it (centre, radius `bound`).
typedef struct chainRound
{
	b3Vec3 a, b, centre;
	float radius, bound;
	b3Filter filter;
	bool round;
} chainRound;

// Centre and radius of a sphere around the round shape [a, b] with radius r.
static void chainBound( b3Vec3 a, b3Vec3 b, float r, b3Vec3* centre, float* bound )
{
	*centre = b3MulSV( 0.5f, b3Add( a, b ) );
	*bound = 0.5f * b3Length( b3Sub( b, a ) ) + r;
}

// Distance (m) from world point p to the surface of the round shape with core segment [a, b] (<= 0 inside).
static float chainRoundDistance( b3Vec3 a, b3Vec3 b, float radius, b3Vec3 p )
{
	b3Vec3 ab = b3Sub( b, a );
	float len2 = b3Dot( ab, ab );
	float u = len2 > 1.0e-12f ? b3ClampFloat( b3Dot( b3Sub( p, a ), ab ) / len2, 0.0f, 1.0f ) : 0.0f;
	return b3Length( b3Sub( p, b3MulAdd( a, u, ab ) ) ) - radius;
}

// Distance (m) from world point p to the surface of shape `shape` (<= 0 inside). Capsules and spheres exactly;
// other shapes through Box3D's closest point (0 inside).
static float chainSurfaceDistance( b3ShapeId shape, b3Vec3 p )
{
	b3Vec3 a, b;
	float radius;
	if ( chainRoundShape( shape, &a, &b, &radius ) )
		return chainRoundDistance( a, b, radius, p );
	return b3Length( b3Sub( b3Shape_GetClosestPoint( shape, p ), p ) );
}

// Distance between segments [p1, q1] and [p2, q2] (closest points of two segments, clamped; Ericson 5.1.9).
static float chainSegmentDistance( b3Vec3 p1, b3Vec3 q1, b3Vec3 p2, b3Vec3 q2 )
{
	b3Vec3 d1 = b3Sub( q1, p1 ), d2 = b3Sub( q2, p2 ), r = b3Sub( p1, p2 );
	float a = b3Dot( d1, d1 ), e = b3Dot( d2, d2 ), f = b3Dot( d2, r );
	float s, t;
	if ( a <= 1.0e-12f && e <= 1.0e-12f )
		return b3Length( r );
	if ( a <= 1.0e-12f )
	{
		s = 0.0f;
		t = b3ClampFloat( f / e, 0.0f, 1.0f );
	}
	else
	{
		float c = b3Dot( d1, r );
		if ( e <= 1.0e-12f )
		{
			t = 0.0f;
			s = b3ClampFloat( -c / a, 0.0f, 1.0f );
		}
		else
		{
			float b = b3Dot( d1, d2 ), denom = a * e - b * b;
			s = denom > 1.0e-12f ? b3ClampFloat( ( b * f - c * e ) / denom, 0.0f, 1.0f ) : 0.0f;
			t = ( b * s + f ) / e;
			if ( t < 0.0f )
			{
				t = 0.0f;
				s = b3ClampFloat( -c / a, 0.0f, 1.0f );
			}
			else if ( t > 1.0f )
			{
				t = 1.0f;
				s = b3ClampFloat( ( b - c ) / a, 0.0f, 1.0f );
			}
		}
	}
	return b3Length( b3Sub( b3MulAdd( p1, s, d1 ), b3MulAdd( p2, t, d2 ) ) );
}

// World core segment and radius of a capsule or sphere shape; false for other shape types.
static bool chainRoundShape( b3ShapeId shape, b3Vec3* a, b3Vec3* b, float* radius )
{
	b3ShapeType type = b3Shape_GetType( shape );
	if ( type == b3_capsuleShape )
	{
		b3Capsule cap = b3Shape_GetCapsule( shape );
		*a = cap.center1;
		*b = cap.center2;
		*radius = cap.radius;
	}
	else if ( type == b3_sphereShape )
	{
		b3Sphere sph = b3Shape_GetSphere( shape );
		*a = *b = sph.center;
		*radius = sph.radius;
	}
	else
		return false;
	b3WorldTransform t = b3Body_GetTransform( b3Shape_GetBody( shape ) );
	*a = b3Add( b3RotateVector( t.q, *a ), t.p );
	*b = b3Add( b3RotateVector( t.q, *b ), t.p );
	return true;
}

// A link and a shape whose contact points move apart or together faster than this (m/s) can tunnel in one step: Box3D
// keeps contacts from 2 cm apart (its speculative distance), 1.2 m/s at 60 Hz. A deep overlap at lower relative speed
// is a settled one (a skirt panel slid under a seated thigh) and is resolved.
#define RD_CHAIN_TUNNEL_SPEED 1.0f

// Whether link shape `link` (pre-solve enabled: a chain link) may keep its contact with `other` at `point` this step.
static bool chainContactResolvable( b3ShapeId link, b3ShapeId other, b3Pos point )
{
	const rdChainRef* ref = (const rdChainRef*)b3Shape_GetUserData( link );
	if ( ref == NULL )
		return true;
	const rdChains* c = ref->set;
	int i = ref->index;
	b3WorldTransform t = b3Body_GetTransform( c->bodies[c->parent[i]] );
	const float* a = c->anchor + 3 * i;
	b3Vec3 anchor = b3Add( b3RotateVector( t.q, ( b3Vec3 ){ a[0], a[1], a[2] } ), t.p );
	if ( chainSurfaceDistance( other, anchor ) < RD_CHAIN_ANCHOR_SLOP )
		return false;
	b3Vec3 la, lb, oa, ob;
	float lr, or;
	if ( chainRoundShape( link, &la, &lb, &lr ) && chainRoundShape( other, &oa, &ob, &or ) && chainSegmentDistance( la, lb, oa, ob ) < or )
	{
		b3Vec3 rel = b3Sub( b3Body_GetWorldPointVelocity( b3Shape_GetBody( other ), point ), b3Body_GetWorldPointVelocity( c->bodies[i], point ) );
		return b3Length( rel ) < RD_CHAIN_TUNNEL_SPEED;
	}
	return true;
}

static bool chainPreSolve( b3ShapeId shapeA, b3ShapeId shapeB, b3Pos point, b3Vec3 normal, void* context )
{
	(void)normal;
	(void)context;
	// Only chain link shapes enable pre-solve events; links never collide with links.
	if ( b3Shape_ArePreSolveEventsEnabled( shapeA ) )
		return chainContactResolvable( shapeA, shapeB, point );
	if ( b3Shape_ArePreSolveEventsEnabled( shapeB ) )
		return chainContactResolvable( shapeB, shapeA, point );
	return true;
}

static int chainOk( const rdChains* c, int first, int count )
{
	return c != NULL && first >= 0 && count >= 0 && first + count <= c->count;
}

// Creates an empty chain set in world w with room for `capacity` bodies and `pairCapacity` pair joints; with softContact != 0
// its shapes enable soft contact (rd_world_create softHertz). Returns 0 on invalid input or allocation failure.
EMSCRIPTEN_KEEPALIVE rdChains* rd_chains_create( rdWorld* w, int capacity, int pairCapacity, int softContact )
{
	if ( w == NULL || capacity < 1 || capacity > 4096 || pairCapacity < 0 || pairCapacity > 4096 )
		return NULL;
	rdChains* c = calloc( 1, sizeof( rdChains ) );
	if ( c == NULL )
		return NULL;
	c->world = w;
	c->capacity = capacity;
	c->pairCapacity = pairCapacity;
	c->softContact = softContact != 0;
	c->bodies = calloc( (size_t)capacity, sizeof( b3BodyId ) );
	c->isLink = calloc( (size_t)capacity, 1 );
	c->parent = calloc( (size_t)capacity, sizeof( int ) );
	c->joints = calloc( (size_t)capacity, sizeof( b3JointId ) );
	c->force = calloc( (size_t)capacity * 3, sizeof( float ) );
	c->pairs = calloc( (size_t)( pairCapacity > 0 ? pairCapacity : 1 ), sizeof( b3JointId ) );
	// At least RD_CHAIN_IO_MIN_SLOTS slots: rd_chains_add_link reads its definition from the first four.
	c->io = calloc( (size_t)( capacity > RD_CHAIN_IO_MIN_SLOTS ? capacity : RD_CHAIN_IO_MIN_SLOTS ) * RD_CHAIN_IO_FLOATS, sizeof( float ) );
	c->anchor = calloc( (size_t)capacity * 3, sizeof( float ) );
	c->refs = calloc( (size_t)capacity, sizeof( rdChainRef ) );
	c->shapes = calloc( (size_t)capacity, sizeof( b3ShapeId ) );
	c->slot = calloc( (size_t)capacity, sizeof( int ) );
	c->ignoreSlots = calloc( (size_t)capacity, sizeof( uint64_t ) );
	c->softSlots = calloc( (size_t)capacity, sizeof( uint64_t ) );
	c->round = calloc( (size_t)capacity, sizeof( chainRound ) );
	if ( !c->bodies || !c->isLink || !c->parent || !c->joints || !c->force || !c->pairs || !c->io || !c->anchor || !c->refs || !c->shapes ||
		 !c->slot || !c->ignoreSlots || !c->softSlots || !c->round )
	{
		free( c->bodies );
		free( c->isLink );
		free( c->parent );
		free( c->joints );
		free( c->force );
		free( c->pairs );
		free( c->io );
		free( c->anchor );
		free( c->refs );
		free( c->shapes );
		free( c->slot );
		free( c->ignoreSlots );
		free( c->softSlots );
		free( c->round );
		free( c );
		return NULL;
	}
	b3World_SetPreSolveCallback( w->id, chainPreSolve, NULL );
	return c;
}

// The set's I/O buffer: max(capacity, 4) * 13 floats. Every rd_chains_* call that takes or returns per-body data
// uses it, at body index * 13 (frames: 7 floats, states: 13, local rotations: 4, drives: 2).
EMSCRIPTEN_KEEPALIVE float* rd_chains_io( rdChains* c )
{
	return c == NULL ? NULL : c->io;
}

// Frees the set; with destroyBodies != 0 also destroys its bodies (their joints go with them), which needs the
// world alive. A destroyed world already took the bodies: pass 0.
EMSCRIPTEN_KEEPALIVE void rd_chains_destroy( rdChains* c, int destroyBodies )
{
	if ( c == NULL )
		return;
	for ( int i = c->count - 1; destroyBodies && i >= 0; --i )
		b3DestroyBody( c->bodies[i] );
	free( c->bodies );
	free( c->isLink );
	free( c->parent );
	free( c->joints );
	free( c->force );
	free( c->pairs );
	free( c->io );
	free( c->anchor );
	free( c->refs );
	free( c->shapes );
	free( c->slot );
	free( c->ignoreSlots );
	free( c->softSlots );
	free( c->round );
	free( c );
}

// A capsule shape of set c on body id; `ref` (links) marks it as a chain link for the anchored-contact rule.
static b3ShapeId chainShape( const rdChains* c, b3BodyId id, const float* cap, float radius, float density, float friction, uint32_t category,
							 uint32_t mask, rdChainRef* ref )
{
	b3ShapeDef sd = b3DefaultShapeDef();
	sd.enableSoftContact = c->softContact;
	sd.density = density;
	sd.baseMaterial.friction = friction;
	sd.filter.categoryBits = category;
	sd.filter.maskBits = mask;
	sd.userData = ref;
	sd.enablePreSolveEvents = ref != NULL;
	b3Capsule capsule = { { cap[0], cap[1], cap[2] }, { cap[3], cap[4], cap[5] }, radius };
	return b3CreateCapsuleShape( id, &sd, &capsule );
}

// Adds a kinematic driver at io[0..7) (world frame). params (io[7..15)): c1 xyz, c2 xyz, radius, friction;
// radius <= 0 makes a bare anchor without a shape. Returns the body index.
EMSCRIPTEN_KEEPALIVE int rd_chains_add_driver( rdChains* c, uint32_t category, uint32_t mask )
{
	if ( c == NULL )
		return RD_ERR_STATE;
	if ( c->count >= c->capacity )
		return RD_ERR_FULL;
	const float* io = c->io;
	b3Transform t;
	int err = readFrame( io, &t );
	if ( err != 0 )
		return err;
	if ( !allFinite( io + 7, 8 ) )
		return RD_ERR_NONFINITE;
	float radius = io[13], friction = io[14];
	if ( friction < 0.0f )
		return RD_ERR_PARAM;
	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = b3_kinematicBody;
	bd.position = t.p;
	bd.rotation = t.q;
	bd.enableSleep = false;
	b3BodyId id = b3CreateBody( c->world->id, &bd );
	int i = c->count++;
	c->shapes[i] = b3_nullShapeId;
	c->slot[i] = -1;
	if ( radius > 0.0f )
	{
		c->shapes[i] = chainShape( c, id, io + 7, radius, 1.0f, friction, category, mask, NULL );
		if ( c->slotCount < 64 )
			c->slot[i] = c->slotCount++;
	}
	c->bodies[i] = id;
	c->isLink[i] = 0;
	c->parent[i] = -1;
	return i;
}

// Adds a dynamic link joined to body `parent` of this set. io layout (32 floats):
// [0..7) world frame; [7..13) capsule c1, c2 (body-local); 13 radius; 14 density; 15 friction; 16 linear damping;
// 17 angular damping; 18 gravity scale; [19..26) joint frame A (parent-local); [26..33) joint frame B (link-local);
// 33 cone; 34 twist lower; 35 twist upper; 36 spring hertz; 37 spring damping ratio; [38..41) constant world
// force (N, applied every step while awake); 41 sleep threshold (m/s; <= 0: never sleeps); 42 mass scale and 43
// inertia scale (>= 1) over the capsule's own (a light link carrying a much heavier one: see ChainRig); 44 axial
// inertia floor in [0, 1], a fraction of the transverse inertia (a thin capsule spins about its own axis at almost
// no cost: twist rattled at 100-200 rad/s inside its limit). Returns the index.
EMSCRIPTEN_KEEPALIVE int rd_chains_add_link( rdChains* c, int parent, uint32_t category, uint32_t mask )
{
	if ( c == NULL )
		return RD_ERR_STATE;
	if ( c->count >= c->capacity )
		return RD_ERR_FULL;
	if ( parent < 0 || parent >= c->count )
		return RD_ERR_INDEX;
	const float* io = c->io;
	b3Transform t, fa, fb;
	int err = readFrame( io, &t );
	if ( err == 0 )
		err = readFrame( io + 19, &fa );
	if ( err == 0 )
		err = readFrame( io + 26, &fb );
	if ( err != 0 )
		return err;
	if ( !allFinite( io + 7, 12 ) || !allFinite( io + 33, 12 ) )
		return RD_ERR_NONFINITE;
	float radius = io[13], density = io[14], friction = io[15], linDamp = io[16], angDamp = io[17];
	float cone = io[33], twistLo = io[34], twistHi = io[35], hertz = io[36], damping = io[37];
	float massScale = io[42], inertiaScale = io[43], axialFloor = io[44];
	if ( !( radius > 0.0f ) || !( density > 0.0f ) || friction < 0.0f || linDamp < 0.0f || angDamp < 0.0f || cone < 0.0f ||
		 cone > 3.14159265f || twistLo > twistHi || twistLo < -3.1f || twistHi > 3.1f || hertz < 0.0f || damping < 0.0f ||
		 !( massScale >= 1.0f ) || !( inertiaScale >= 1.0f ) || massScale > 1.0e6f || inertiaScale > 1.0e9f || !( axialFloor >= 0.0f ) ||
		 axialFloor > 1.0f )
		return RD_ERR_PARAM;
	b3BodyDef bd = b3DefaultBodyDef();
	bd.type = b3_dynamicBody;
	bd.position = t.p;
	bd.rotation = t.q;
	bd.linearDamping = linDamp;
	bd.angularDamping = angDamp;
	bd.gravityScale = io[18];
	bd.enableSleep = io[41] > 0.0f;
	if ( io[41] > 0.0f )
		bd.sleepThreshold = io[41];
	b3BodyId id = b3CreateBody( c->world->id, &bd );
	int i = c->count;
	c->refs[i] = ( rdChainRef ){ c, i };
	c->shapes[i] = chainShape( c, id, io + 7, radius, density, friction, category, mask, &c->refs[i] );
	c->slot[i] = -1;
	c->ignoreSlots[i] = 0;
	c->softSlots[i] = 0;
	b3Vec3 axis = b3Sub( ( b3Vec3 ){ io[10], io[11], io[12] }, ( b3Vec3 ){ io[7], io[8], io[9] } );
	float axisLength = b3Length( axis );
	if ( massScale > 1.0f || inertiaScale > 1.0f || ( axialFloor > 0.0f && axisLength > 1.0e-6f ) )
	{
		b3MassData md = b3Body_GetMassData( id );
		md.mass *= massScale;
		md.inertia.cx = b3MulSV( inertiaScale, md.inertia.cx );
		md.inertia.cy = b3MulSV( inertiaScale, md.inertia.cy );
		md.inertia.cz = b3MulSV( inertiaScale, md.inertia.cz );
		if ( axialFloor > 0.0f && axisLength > 1.0e-6f )
		{
			// Axial inertia a.I.a raised to axialFloor x the transverse ((trace - axial) / 2) along a a^T.
			b3Vec3 a = b3MulSV( 1.0f / axisLength, axis );
			b3Vec3 ia = { b3Dot( md.inertia.cx, a ), b3Dot( md.inertia.cy, a ), b3Dot( md.inertia.cz, a ) };
			float axial = b3Dot( ia, a );
			float transverse = 0.5f * ( md.inertia.cx.x + md.inertia.cy.y + md.inertia.cz.z - axial );
			float add = axialFloor * transverse - axial;
			if ( add > 0.0f )
			{
				md.inertia.cx = b3MulAdd( md.inertia.cx, add * a.x, a );
				md.inertia.cy = b3MulAdd( md.inertia.cy, add * a.y, a );
				md.inertia.cz = b3MulAdd( md.inertia.cz, add * a.z, a );
			}
		}
		b3Body_SetMassData( id, md );
	}

	b3SphericalJointDef jd = b3DefaultSphericalJointDef();
	if ( c->world->constraintHertz > 0.0f )
		jd.base.constraintHertz = c->world->constraintHertz;
	jd.base.constraintDampingRatio = c->world->constraintDamping;
	jd.base.bodyIdA = c->bodies[parent];
	jd.base.bodyIdB = id;
	jd.base.localFrameA = fa;
	jd.base.localFrameB = fb;
	jd.enableConeLimit = cone > 0.0f;
	jd.coneAngle = cone;
	jd.enableTwistLimit = true;
	jd.lowerTwistAngle = twistLo;
	jd.upperTwistAngle = twistHi;
	jd.enableSpring = hertz > 0.0f;
	jd.hertz = hertz;
	jd.dampingRatio = damping;
	jd.targetRotation = b3Quat_identity;
	c->count++;
	c->bodies[i] = id;
	c->isLink[i] = 1;
	c->parent[i] = parent;
	c->joints[i] = b3CreateSphericalJoint( c->world->id, &jd );
	c->anchor[3 * i] = fa.p.x;
	c->anchor[3 * i + 1] = fa.p.y;
	c->anchor[3 * i + 2] = fa.p.z;
	c->force[3 * i] = io[38];
	c->force[3 * i + 1] = io[39];
	c->force[3 * i + 2] = io[40];
	if ( io[38] != 0.0f || io[39] != 0.0f || io[40] != 0.0f )
		c->forceCount++;
	return i;
}

// Soft distance joint between links a and b. io: local anchor A xyz, local anchor B xyz, rest length, min length,
// max length, hertz, damping ratio (11 floats). hertz 0: a rigid limit between min and max only.
EMSCRIPTEN_KEEPALIVE int rd_chains_add_pair( rdChains* c, int a, int b )
{
	if ( c == NULL )
		return RD_ERR_STATE;
	if ( c->pairCount >= c->pairCapacity )
		return RD_ERR_FULL;
	if ( a < 0 || b < 0 || a >= c->count || b >= c->count || a == b || !c->isLink[a] || !c->isLink[b] )
		return RD_ERR_INDEX;
	const float* io = c->io;
	if ( !allFinite( io, 11 ) )
		return RD_ERR_NONFINITE;
	float length = io[6], minLength = io[7], maxLength = io[8], hertz = io[9], damping = io[10];
	if ( !( length > 0.0f ) || minLength < 0.0f || minLength > length || maxLength < length || hertz < 0.0f || damping < 0.0f )
		return RD_ERR_PARAM;
	b3DistanceJointDef jd = b3DefaultDistanceJointDef();
	jd.base.bodyIdA = c->bodies[a];
	jd.base.bodyIdB = c->bodies[b];
	jd.base.localFrameA.p = ( b3Vec3 ){ io[0], io[1], io[2] };
	jd.base.localFrameB.p = ( b3Vec3 ){ io[3], io[4], io[5] };
	jd.length = length;
	jd.enableLimit = true;
	jd.minLength = minLength;
	jd.maxLength = maxLength;
	jd.enableSpring = hertz > 0.0f;
	jd.hertz = hertz;
	jd.dampingRatio = damping;
	c->pairs[c->pairCount] = b3CreateDistanceJoint( c->world->id, &jd );
	return c->pairCount++;
}

// Disables collision between link `link` of this set and body `body` of the world's own table (a filter joint):
// a body capsule the link overlaps in its rest pose (a strand rooted inside the head). Uses a pair slot.
EMSCRIPTEN_KEEPALIVE int rd_chains_ignore( rdChains* c, int link, int body )
{
	if ( c == NULL )
		return RD_ERR_STATE;
	if ( c->pairCount >= c->pairCapacity )
		return RD_ERR_FULL;
	if ( link < 0 || link >= c->count || !c->isLink[link] || !bodyOk( c->world, body ) )
		return RD_ERR_INDEX;
	b3FilterJointDef fd = b3DefaultFilterJointDef();
	fd.base.bodyIdA = c->bodies[link];
	fd.base.bodyIdB = c->world->bodies[body];
	c->pairs[c->pairCount] = b3CreateFilterJoint( c->world->id, &fd );
	return c->pairCount++;
}

// Disables collision between link `link` and body `other` of this set (a collider driver its rest pose overlaps).
// Uses a pair slot.
EMSCRIPTEN_KEEPALIVE int rd_chains_ignore_own( rdChains* c, int link, int other )
{
	if ( c == NULL )
		return RD_ERR_STATE;
	if ( c->pairCount >= c->pairCapacity )
		return RD_ERR_FULL;
	if ( link < 0 || link >= c->count || !c->isLink[link] || other < 0 || other >= c->count || other == link )
		return RD_ERR_INDEX;
	b3FilterJointDef fd = b3DefaultFilterJointDef();
	fd.base.bodyIdA = c->bodies[link];
	fd.base.bodyIdB = c->bodies[other];
	c->pairs[c->pairCount] = b3CreateFilterJoint( c->world->id, &fd );
	if ( c->slot[other] >= 0 )
		c->ignoreSlots[link] |= (uint64_t)1 << c->slot[other];
	return c->pairCount++;
}

// Marks collider `other` of this set as resting against link `link` at build (it overlapped it then): rd_chains_project
// leaves that pair to the soft contact (projecting a resting overlap pushed a skirt panel off a thigh into the hips).
EMSCRIPTEN_KEEPALIVE int rd_chains_soft_own( rdChains* c, int link, int other )
{
	if ( c == NULL )
		return RD_ERR_STATE;
	if ( link < 0 || link >= c->count || !c->isLink[link] || other < 0 || other >= c->count || other == link )
		return RD_ERR_INDEX;
	if ( c->slot[other] >= 0 )
		c->softSlots[link] |= (uint64_t)1 << c->slot[other];
	return 0;
}

// Closest points of segments [p1, q1] and [p2, q2] (Ericson 5.1.9): *c1 on the first, *c2 on the second.
static void chainClosestPoints( b3Vec3 p1, b3Vec3 q1, b3Vec3 p2, b3Vec3 q2, b3Vec3* c1, b3Vec3* c2 )
{
	b3Vec3 d1 = b3Sub( q1, p1 ), d2 = b3Sub( q2, p2 ), r = b3Sub( p1, p2 );
	float a = b3Dot( d1, d1 ), e = b3Dot( d2, d2 ), f = b3Dot( d2, r );
	float s = 0.0f, t = 0.0f;
	if ( a <= 1.0e-12f && e <= 1.0e-12f )
	{
	}
	else if ( a <= 1.0e-12f )
		t = b3ClampFloat( f / e, 0.0f, 1.0f );
	else
	{
		float cc = b3Dot( d1, r );
		if ( e <= 1.0e-12f )
			s = b3ClampFloat( -cc / a, 0.0f, 1.0f );
		else
		{
			float b = b3Dot( d1, d2 ), denom = a * e - b * b;
			s = denom > 1.0e-12f ? b3ClampFloat( ( b * f - cc * e ) / denom, 0.0f, 1.0f ) : 0.0f;
			t = ( b * s + f ) / e;
			if ( t < 0.0f )
			{
				t = 0.0f;
				s = b3ClampFloat( -cc / a, 0.0f, 1.0f );
			}
			else if ( t > 1.0f )
			{
				t = 1.0f;
				s = b3ClampFloat( ( b - cc ) / a, 0.0f, 1.0f );
			}
		}
	}
	*c1 = b3MulAdd( p1, s, d1 );
	*c2 = b3MulAdd( p2, t, d2 );
}

// Reads every collider's world shape and filter into c->round. The projection turns links only: the colliders (drivers)
// stay where the step left them through it, so it reads each once per call, not once per link it tests.
static void chainReadColliders( rdChains* c )
{
	for ( int d = 0; d < c->count; ++d )
	{
		if ( c->slot[d] < 0 )
			continue;
		chainRound* s = c->round + d;
		s->round = chainRoundShape( c->shapes[d], &s->a, &s->b, &s->radius );
		if ( s->round )
			chainBound( s->a, s->b, s->radius, &s->centre, &s->bound );
		s->filter = b3Shape_GetFilter( c->shapes[d] );
	}
}

// Summed overlap (m) of segment [a, b] with radius r and the colliders of set c in slots `slots` (c->round as read by
// chainReadColliders).
static float chainIgnoredOverlap( const rdChains* c, uint64_t slots, b3Vec3 a, b3Vec3 b, float r )
{
	float deepest = 0.0f;
	for ( int d = 0; slots != 0 && d < c->count; ++d )
	{
		int slot = c->slot[d];
		if ( slot < 0 || ( ( slots >> slot ) & 1u ) == 0 )
			continue;
		const chainRound* s = c->round + d;
		if ( !s->round )
			continue;
		b3Vec3 p1, p2;
		chainClosestPoints( a, b, s->a, s->b, &p1, &p2 );
		deepest += b3MaxFloat( 0.0f, r + s->radius - b3Length( b3Sub( p1, p2 ) ) );
	}
	return deepest;
}

// Overlap a link may keep with a collider of its set after rd_chains_project (m).
#define RD_CHAIN_PROJECT_SLOP 0.0005f
// A link and a collider whose bounding spheres are this far apart (m) or more overlap by less than -1 mm, far under the
// slop whatever the rounding: rd_chains_project skips them before computing their closest points.
#define RD_CHAIN_PROJECT_BOUND_GAP 0.001f
// Largest turn (rad) one projection applies to a link.
#define RD_CHAIN_PROJECT_MAX_TURN 0.35f
// A projection moves nothing it turns (the link, its chain below it and the chains branching off them) further than
// this in one step (m): a resting overlap is taken out over a few frames instead of in one jump. A turn sized by the
// contact point alone, near the joint, swung a 30 cm hair block's tips 80 mm in a step.
#define RD_CHAIN_PROJECT_MAX_STEP 0.008f
// Speed (m/s) below which a link's overlap with a collider counts as resting: the collider relative to the body the
// chain hangs from, and the link relative to the collider.
#define RD_CHAIN_PROJECT_REST_SPEED 0.15f

// Link k hangs from link i (or is it): i is on its parent path (links only; parents precede their children).
static bool chainInSubtree( const rdChains* c, int k, int i )
{
	int up = k;
	while ( up >= 0 && up != i && c->isLink[up] )
		up = c->parent[up];
	return up == i;
}

// Contacts are soft (the world's contact hertz) and a chain's joint springs are stiff, so a spring pressing a link onto a
// collider of its set (her body copies, the joints' colliders) settles centimetres inside it: a skirt held in its
// styled shape pressed into her thighs as she sat. After a step, each link overlapping a collider it meets (filters,
// pair exclusions) is turned about its joint anchor out of it, with the links hanging from it, as the classic springs
// place their tails outside their colliders, and its velocity into the collider is removed. A link whose anchor is inside the collider cannot leave it
// by turning and is left to the contact rules. Links [first, first + count); returns the number of links turned.
EMSCRIPTEN_KEEPALIVE int rd_chains_project( rdChains* c, int first, int count )
{
	if ( !chainOk( c, first, count ) )
		return RD_ERR_INDEX;
	int turned = 0;
	chainReadColliders( c );
	for ( int i = first; i < first + count; ++i )
	{
		if ( !c->isLink[i] || B3_IS_NULL( c->shapes[i] ) )
			continue;
		b3Filter lf = b3Shape_GetFilter( c->shapes[i] );
		// The link's world shape, read again after each turn of it below (nothing else moves it here).
		b3Vec3 la, lb, lc;
		float lr, lbound = 0.0f;
		bool linkRound = chainRoundShape( c->shapes[i], &la, &lb, &lr );
		if ( linkRound )
			chainBound( la, lb, lr, &lc, &lbound );
		bool moved = false;
		for ( int d = 0; d < c->count; ++d )
		{
			int slot = c->slot[d];
			if ( slot < 0 || ( ( c->ignoreSlots[i] | c->softSlots[i] ) >> slot ) & 1u )
				continue;
			const chainRound* col = c->round + d;
			b3Filter df = col->filter;
			if ( ( lf.categoryBits & df.maskBits ) == 0 || ( df.categoryBits & lf.maskBits ) == 0 )
				continue;
			if ( !linkRound || !col->round )
				continue;
			float reachBoth = lbound + col->bound + RD_CHAIN_PROJECT_BOUND_GAP;
			if ( b3LengthSquared( b3Sub( lc, col->centre ) ) > reachBoth * reachBoth )
				continue;
			b3Vec3 ca = col->a, cb = col->b;
			float cr = col->radius;
			b3Vec3 pl, pc;
			chainClosestPoints( la, lb, ca, cb, &pl, &pc );
			b3Vec3 gap = b3Sub( pl, pc );
			float dist = b3Length( gap );
			float pen = lr + cr - dist;
			if ( pen <= RD_CHAIN_PROJECT_SLOP || dist < 1.0e-5f )
				continue;
			b3WorldTransform pt = b3Body_GetTransform( c->bodies[c->parent[i]] );
			const float* an = c->anchor + 3 * i;
			b3Vec3 anchor = b3Add( b3RotateVector( pt.q, ( b3Vec3 ){ an[0], an[1], an[2] } ), pt.p );
			if ( chainRoundDistance( ca, cb, cr, anchor ) < RD_CHAIN_ANCHOR_SLOP )
				continue;
			b3Vec3 n = b3MulSV( 1.0f / dist, gap );
			b3Vec3 r = b3Sub( pl, anchor );
			float lever = b3Length( r );
			b3Vec3 axis = b3Cross( r, n );
			float axisLength = b3Length( axis );
			if ( lever < 1.0e-3f || axisLength < 1.0e-4f * lever )
				continue;
			// Turning by angle moves the contact point by about lever * angle along n * (|axis| / lever).
			float reach = axisLength;
			// Only resting overlaps: a collider still relative to the body the chain hangs from (her seated thighs under a
			// skirt hanging from her hips), with the link resting on it. A collider moving through the link (her arm raised
			// through a strand as she is lifted by the hand) or a link swinging into one (her hair as her body stops) is
			// left to the soft contact: projected every step, those fought the springs and flung the strands.
			int root = c->parent[i];
			while ( root >= 0 && c->isLink[root] )
				root = c->parent[root];
			b3Vec3 vc = b3Body_GetWorldPointVelocity( c->bodies[d], pl );
			if ( root >= 0 && b3Length( b3Sub( vc, b3Body_GetWorldPointVelocity( c->bodies[root], pl ) ) ) > RD_CHAIN_PROJECT_REST_SPEED )
				continue;
			if ( b3Length( b3Sub( vc, b3Body_GetWorldPointVelocity( c->bodies[i], pl ) ) ) > RD_CHAIN_PROJECT_REST_SPEED )
				continue;
			// The farthest point the turn moves: an end of a link in the subtree (the subtree test as in the turn below).
			float extent = lever;
			for ( int k = i; k < c->count; ++k )
			{
				if ( !c->isLink[k] || !chainInSubtree( c, k, i ) )
					continue;
				b3Vec3 ka, kb;
				float kr;
				if ( chainRoundShape( c->shapes[k], &ka, &kb, &kr ) )
					extent = b3MaxFloat( extent, b3MaxFloat( b3Length( b3Sub( ka, anchor ) ), b3Length( b3Sub( kb, anchor ) ) ) + kr );
			}
			float push = pen - 0.5f * RD_CHAIN_PROJECT_SLOP;
			float angle = b3MinFloat( b3MinFloat( push / reach, RD_CHAIN_PROJECT_MAX_STEP / extent ), RD_CHAIN_PROJECT_MAX_TURN );
			b3Quat turn = b3MakeQuatFromAxisAngle( b3MulSV( 1.0f / axisLength, axis ), angle );
			// Only out of the body, never into another part of it: a link pinched between two colliders (a strand between
			// her raised arm and her back; a skirt panel pressed by the thigh toward the hips it skips) was pushed from one
			// into the other step after step and flailed. The turn must reduce the link's summed overlap with every collider
			// of the set (met, skipped or resting); otherwise the soft contacts share it out.
			{
				uint64_t all = c->slotCount >= 64 ? ~(uint64_t)0 : ( ( (uint64_t)1 << c->slotCount ) - 1 );
				b3Vec3 ta = b3Add( anchor, b3RotateVector( turn, b3Sub( la, anchor ) ) );
				b3Vec3 tb = b3Add( anchor, b3RotateVector( turn, b3Sub( lb, anchor ) ) );
				if ( chainIgnoredOverlap( c, all, ta, tb, lr ) > chainIgnoredOverlap( c, all, la, lb, lr ) - 0.5f * angle * reach )
					continue;
			}
			b3BodyId id = c->bodies[i];
			// Velocity of the contact point into the collider (relative to it) is removed by a turn about the anchor.
			b3Vec3 vRel = b3Sub( b3Body_GetWorldPointVelocity( id, pl ), b3Body_GetWorldPointVelocity( c->bodies[d], pl ) );
			float vn = b3Dot( vRel, n );
			b3Vec3 dw = b3Vec3_zero;
			if ( vn < 0.0f )
				dw = b3MulSV( 1.0f / ( lever * lever ), b3Cross( r, b3MulSV( -vn, n ) ) );
			// The link and everything hanging from it turn together, its own chain and every chain branching off it (a
			// strand rooted on a lock's link): turning only its own chain tore the branches' joints apart, and they snapped
			// back as whips (up to 450 mm a frame at a strand tip as she was lifted by the hand).
			for ( int k = i; k < c->count; ++k )
			{
				if ( !c->isLink[k] || !chainInSubtree( c, k, i ) )
					continue;
				b3BodyId kid = c->bodies[k];
				b3WorldTransform kt = b3Body_GetTransform( kid );
				b3Vec3 kp = b3Add( anchor, b3RotateVector( turn, b3Sub( kt.p, anchor ) ) );
				b3Quat kq = b3NormalizeQuat( b3MulQuat( turn, kt.q ) );
				b3Body_SetTransform( kid, kp, kq );
				if ( vn < 0.0f )
				{
					b3Vec3 com = b3Add( kp, b3RotateVector( kq, b3Body_GetLocalCenter( kid ) ) );
					b3Body_SetAngularVelocity( kid, b3Add( b3Body_GetAngularVelocity( kid ), dw ) );
					b3Body_SetLinearVelocity( kid, b3Add( b3Body_GetLinearVelocity( kid ), b3Cross( dw, b3Sub( com, anchor ) ) ) );
				}
			}
			moved = true;
			linkRound = chainRoundShape( c->shapes[i], &la, &lb, &lr );
			if ( linkRound )
				chainBound( la, lb, lr, &lc, &lbound );
		}
		turned += moved ? 1 : 0;
	}
	return turned;
}

// Drives of links [first, first + count): io[13 i ..] spring hertz, spring damping ratio, linear damping, angular
// damping (1/s), gravity scale, spring target rotation x y z w (joint frame B relative to frame A; unit). Validated first.
EMSCRIPTEN_KEEPALIVE int rd_chains_tune( rdChains* c, int first, int count )
{
	if ( !chainOk( c, first, count ) )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
	{
		const float* d = c->io + RD_CHAIN_IO_FLOATS * i;
		if ( !c->isLink[i] )
			return RD_ERR_INDEX;
		if ( !allFinite( d, 9 ) )
			return RD_ERR_NONFINITE;
		if ( d[0] < 0.0f || d[1] < 0.0f || d[2] < 0.0f || d[3] < 0.0f )
			return RD_ERR_PARAM;
		float n2 = d[5] * d[5] + d[6] * d[6] + d[7] * d[7] + d[8] * d[8];
		if ( n2 < 0.98f || n2 > 1.02f )
			return RD_ERR_QUAT;
	}
	for ( int i = first; i < first + count; ++i )
	{
		const float* d = c->io + RD_CHAIN_IO_FLOATS * i;
		b3SphericalJoint_EnableSpring( c->joints[i], d[0] > 0.0f );
		b3SphericalJoint_SetSpringHertz( c->joints[i], d[0] );
		b3SphericalJoint_SetSpringDampingRatio( c->joints[i], d[1] );
		b3SphericalJoint_SetTargetRotation( c->joints[i], b3NormalizeQuat( ( b3Quat ){ { d[5], d[6], d[7] }, d[8] } ) );
		b3Body_SetLinearDamping( c->bodies[i], d[2] );
		b3Body_SetAngularDamping( c->bodies[i], d[3] );
		b3Body_SetGravityScale( c->bodies[i], d[4] );
	}
	return 0;
}

// Moves drivers [first, first + count) toward the frames at io[13 i] over timeStep (with matching velocities),
// then applies the links' constant forces for the coming step. Validated first.
EMSCRIPTEN_KEEPALIVE int rd_chains_track( rdChains* c, int first, int count, float timeStep )
{
	if ( !chainOk( c, first, count ) )
		return RD_ERR_INDEX;
	if ( !( timeStep > 0.0f ) || !finiteScalar( timeStep ) )
		return RD_ERR_PARAM;
	for ( int i = first; i < first + count; ++i )
	{
		b3Transform t;
		if ( c->isLink[i] )
			return RD_ERR_INDEX;
		int err = readFrame( c->io + RD_CHAIN_IO_FLOATS * i, &t );
		if ( err != 0 )
			return err;
	}
	for ( int i = first; i < first + count; ++i )
	{
		b3Transform t;
		readFrame( c->io + RD_CHAIN_IO_FLOATS * i, &t );
		b3WorldTransform target = { t.p, t.q };
		b3Body_SetTargetTransform( c->bodies[i], target, timeStep, true );
	}
	if ( c->forceCount > 0 )
	{
		for ( int i = 0; i < c->count; ++i )
		{
			const float* f = c->force + 3 * i;
			if ( f[0] != 0.0f || f[1] != 0.0f || f[2] != 0.0f )
				b3Body_ApplyForceToCenter( c->bodies[i], ( b3Vec3 ){ f[0], f[1], f[2] }, false );
		}
	}
	return 0;
}

// Teleports bodies [first, first + count) to the states at io[13 i] (p, q xyzw, v, w) and wakes them.
EMSCRIPTEN_KEEPALIVE int rd_chains_set( rdChains* c, int first, int count )
{
	if ( !chainOk( c, first, count ) )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
	{
		const float* s = c->io + RD_CHAIN_IO_FLOATS * i;
		b3Transform t;
		int err = readFrame( s, &t );
		if ( err != 0 )
			return err;
		if ( !allFinite( s + 7, 6 ) )
			return RD_ERR_NONFINITE;
	}
	for ( int i = first; i < first + count; ++i )
	{
		const float* s = c->io + RD_CHAIN_IO_FLOATS * i;
		b3Transform t;
		readFrame( s, &t );
		b3BodyId id = c->bodies[i];
		b3Body_SetTransform( id, t.p, t.q );
		b3Body_SetLinearVelocity( id, ( b3Vec3 ){ s[7], s[8], s[9] } );
		b3Body_SetAngularVelocity( id, ( b3Vec3 ){ s[10], s[11], s[12] } );
		if ( c->isLink[i] )
			b3Body_SetAwake( id, true );
	}
	return 0;
}

static void writeState( b3BodyId id, float* o )
{
	b3WorldTransform t = b3Body_GetTransform( id );
	b3Vec3 v = b3Body_GetLinearVelocity( id );
	b3Vec3 a = b3Body_GetAngularVelocity( id );
	o[0] = t.p.x;
	o[1] = t.p.y;
	o[2] = t.p.z;
	o[3] = t.q.v.x;
	o[4] = t.q.v.y;
	o[5] = t.q.v.z;
	o[6] = t.q.s;
	o[7] = v.x;
	o[8] = v.y;
	o[9] = v.z;
	o[10] = a.x;
	o[11] = a.y;
	o[12] = a.z;
}

// Reads bodies [first, first + count) into io[13 i]: world state (p, q xyzw, v, w).
EMSCRIPTEN_KEEPALIVE int rd_chains_read( rdChains* c, int first, int count )
{
	if ( !chainOk( c, first, count ) )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
		writeState( c->bodies[i], c->io + RD_CHAIN_IO_FLOATS * i );
	return 0;
}

// The pose write-back: for links [first, first + count), io[13 i .. +4) = rotation relative to the parent body
// (conj(q_parent) q_link, x y z w, positive w), and io[13 i + 4] = 1 when the link is awake, else 0. Returns the
// number of awake links.
EMSCRIPTEN_KEEPALIVE int rd_chains_read_local( rdChains* c, int first, int count )
{
	if ( !chainOk( c, first, count ) )
		return RD_ERR_INDEX;
	int awake = 0;
	for ( int i = first; i < first + count; ++i )
	{
		float* o = c->io + RD_CHAIN_IO_FLOATS * i;
		if ( !c->isLink[i] )
		{
			o[0] = o[1] = o[2] = 0.0f;
			o[3] = 1.0f;
			o[4] = 0.0f;
			continue;
		}
		b3Quat qp = b3Body_GetRotation( c->bodies[c->parent[i]] );
		b3Quat r = b3MulQuat( b3Conjugate( qp ), b3Body_GetRotation( c->bodies[i] ) );
		if ( r.s < 0.0f )
			r = b3NegateQuat( r );
		o[0] = r.v.x;
		o[1] = r.v.y;
		o[2] = r.v.z;
		o[3] = r.s;
		int isAwake = b3Body_IsAwake( c->bodies[i] ) ? 1 : 0;
		o[4] = (float)isAwake;
		awake += isAwake;
	}
	return awake;
}

// Mass (kg) of each body in [first, first + count) into io[13 i] (0 for drivers).
EMSCRIPTEN_KEEPALIVE int rd_chains_masses( rdChains* c, int first, int count )
{
	if ( !chainOk( c, first, count ) )
		return RD_ERR_INDEX;
	for ( int i = first; i < first + count; ++i )
		c->io[RD_CHAIN_IO_FLOATS * i] = c->isLink[i] ? b3Body_GetMass( c->bodies[i] ) : 0.0f;
	return 0;
}

// Box3D's own profile of the world's last step (ms) into out[0..8): step, pairs, collide, solve, prepare
// constraints, integrate velocities, warm start, solve impulses, relax impulses (diagnostics).
EMSCRIPTEN_KEEPALIVE int rd_world_profile( const rdWorld* w, float* out )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	b3Profile p = b3World_GetProfile( w->id );
	out[0] = p.step;
	out[1] = p.pairs;
	out[2] = p.collide;
	out[3] = p.solve;
	out[4] = p.prepareConstraints;
	out[5] = p.integrateVelocities;
	out[6] = p.warmStart;
	out[7] = p.solveImpulses;
	out[8] = p.relaxImpulses;
	return 0;
}

// Reorient the limit basis on the parent without moving the
// anchor or replacing the joint. The next drive uses the same basis.
static int setJointParent( rdWorld* w, int joint, const float* rotation, int kind )
{
	if ( w == NULL )
		return RD_ERR_STATE;
	if ( joint < 0 || joint >= w->jointCount || w->jointKind[joint] != kind )
		return RD_ERR_INDEX;
	b3JointId id = w->joints[joint];
	b3Transform frame = b3Joint_GetLocalFrameA( id );
	int err = readQuat( rotation, &frame.q );
	if ( err != 0 )
		return err;
	// Box3D divides by cos²(swing/2) in the twist Jacobian. Reject an
	// antipodal basis before committing it, including float underflow.
	b3Quat a = b3MulQuat( b3Body_GetRotation( b3Joint_GetBodyA( id ) ), frame.q );
	b3Quat b = b3MulQuat( b3Body_GetRotation( b3Joint_GetBodyB( id ) ), b3Joint_GetLocalFrameB( id ).q );
	b3Quat relative = b3InvMulQuat( a, b );
	if ( !( relative.s * relative.s + relative.v.z * relative.v.z > FLT_MIN ) )
		return RD_ERR_PARAM;
	b3Joint_SetLocalFrameA( id, frame );
	return 0;
}

EMSCRIPTEN_KEEPALIVE int rd_spherical_parent( rdWorld* w, int joint, const float* rotation )
{
	return setJointParent( w, joint, rotation, RD_JOINT_SPHERICAL );
}

EMSCRIPTEN_KEEPALIVE int rd_revolute_parent( rdWorld* w, int joint, const float* rotation )
{
	return setJointParent( w, joint, rotation, RD_JOINT_REVOLUTE );
}
