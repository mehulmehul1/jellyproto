declare module 'particulate' {
  export const VERSION: string;

  export class Vec3 {
    static create(x?: number, y?: number, z?: number): Float32Array;
    static distance(positions: ArrayLike<number>, a: number, b: number): number;
  }

  export class Constraint {
    indices: number[];
    applyConstraint(index: number, p0: Float32Array, p1: Float32Array): void;
  }

  export class DistanceConstraint extends Constraint {
    min: number;
    max: number;
    static create(distance: number | [number, number], indices: number[]): DistanceConstraint;
    setDistance(min: number, max?: number): void;
  }

  export class AxisConstraint extends Constraint {
    static create(start: number, end: number, indices: number[]): AxisConstraint;
  }

  export class PointConstraint extends Constraint {
    position: Float32Array;
    static create(position: number[], indices: number | number[]): PointConstraint;
    setPosition(x: number, y: number, z: number): void;
  }

  export class Force {
    vector: Float32Array;
    applyForce(ix: number, f0: Float32Array, p0: Float32Array, p1: Float32Array): void;
  }

  export class DirectionalForce extends Force {
    static create(vector?: number[]): DirectionalForce;
    set(x: number, y: number, z: number): void;
  }

  export class PointForce extends Force {
    static create(vector?: number[], opts?: { type?: number; radius?: number }): PointForce;
    set(x: number, y: number, z: number): void;
  }

  export class ParticleSystem {
    positions: Float32Array;
    positionsPrev: Float32Array;
    accumulatedForces: Float32Array;
    weights: Float32Array;
    constraints: Constraint[];
    pinConstraints: PointConstraint[];
    forces: Force[];
    static create(particles: number | number[] | Float32Array, iterations?: number): ParticleSystem;
    setWeight(index: number, weight: number): void;
    setWeights(weight: number): void;
    addConstraint(constraint: Constraint): void;
    addPinConstraint(constraint: PointConstraint): void;
    addForce(force: Force): void;
    tick(delta: number): void;
  }
}
