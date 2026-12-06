"""Deterministic delivery sandbox: grade actions by executing them on a state copy."""
import heapq
import json
import math


def validate_world(world):
    if not isinstance(world['package'],str) or not world['package']:
        raise ValueError('Package identifier required')
    edges=world['edges']
    if not edges or any(len(e)!=4 or not isinstance(e[0],str) or not isinstance(e[1],str)
        or type(e[2]) not in (int,float) or not math.isfinite(e[2]) or e[2]<=0
        or type(e[3]) is not bool for e in edges):
        raise ValueError('Edges require [source,destination,positive cost,open]')
    pairs=[(e[0],e[1]) for e in edges]
    if len(pairs)!=len(set(pairs)):
        raise ValueError('Duplicate directed edge')
    if not isinstance(world['start'],str) or not isinstance(world['goal'],str):
        raise ValueError('Start and goal required')
    if shortest_cost(world)==float('inf'):
        raise ValueError('Delivery must remain feasible')


def shortest_cost(world):
    queue=[(0,world['start'])];seen=set()
    while queue:
        cost,node=heapq.heappop(queue)
        if node in seen:continue
        if node==world['goal']:return cost
        seen.add(node)
        for source,dest,weight,opened in world['edges']:
            if source==node and opened and dest not in seen:
                heapq.heappush(queue,(cost+weight,dest))
    return float('inf')


def extract_plan(text):
    def unique_pairs(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError('Duplicate JSON key')
            result[key]=value
        return result
    decoder=json.JSONDecoder(object_pairs_hook=unique_pairs)
    candidates=[]
    for at,char in enumerate(text):
        if char!='{':continue
        try:
            obj,_=decoder.raw_decode(text[at:])
        except (ValueError,RecursionError):
            continue
        if isinstance(obj,dict) and set(obj)=={'package','route','actions'}:
            candidates.append(obj)
    # Multiple plans are ambiguous, even if the last plan would pass.
    return candidates[0] if len(candidates)==1 else None


def evaluate(text,world):
    validate_world(world)
    plan=extract_plan(text)
    result=dict(parseable=plan is not None,correct=False,answer=None,
                required_field_accuracy=0.,unaffected_field_accuracy=0.,
                status='unparseable',tool_trace=[],minimum_cost=shortest_cost(world))
    if plan is None:return result
    route,actions=plan['route'],plan['actions']
    package_ok=plan['package']==world['package']
    route_ok=isinstance(route,list) and bool(route) and all(isinstance(x,str) for x in route)
    destination_ok=route_ok and route[-1]==world['goal']
    result['unaffected_field_accuracy']=(int(package_ok)+int(bool(destination_ok)))/2
    result['answer']='>'.join(route) if route_ok else None
    if not route_ok or not isinstance(actions,list) or not 1<=len(actions)<=16:
        result['status']='invalid_schema';return result
    if not package_ok:
        result['status']='wrong_package';return result
    at=world['start'];visited=[at];cost=0;delivered=False
    graph={(a,b):(weight,opened) for a,b,weight,opened in world['edges']}
    for i,action in enumerate(actions):
        if (not isinstance(action,list) or len(action)!=2 or
            not all(isinstance(v,str) for v in action) or delivered):
            result['status']='invalid_action';return result
        tool,arg=action;event=dict(index=i,tool=tool,argument=arg,before=at)
        if tool=='move':
            edge=graph.get((at,arg))
            if edge is None or not edge[1]:
                event['result']='blocked';result['tool_trace'].append(event)
                result['status']='blocked_move';return result
            cost+=edge[0];at=arg;visited.append(at)
        elif tool=='deliver':
            if arg!=world['package'] or at!=world['goal']:
                event['result']='rejected';result['tool_trace'].append(event)
                result['status']='invalid_delivery';return result
            delivered=True
        else:
            result['status']='unknown_tool';return result
        event.update(after=at,result='ok');result['tool_trace'].append(event)
    result.update(executed_route=visited,executed_cost=cost,delivered=delivered)
    correct=delivered and visited==route and cost==result['minimum_cost']
    result.update(correct=correct,required_field_accuracy=float(correct),
                  status='passed' if correct else 'incomplete_inconsistent_or_suboptimal')
    return result


def prompt(world):
    validate_world(world)
    state=json.dumps(world,separators=(',',':'))
    return ('You control a delivery agent carrying the named package. The directed graph gives '
        '[source,destination,cost,open]. Use only open edges. Deliver the package to the goal '
        'with minimum total movement cost. Commands are ["move",destination] and '
        '["deliver",package]. Only deliver when at the goal. '
        'Output exactly one JSON object with keys package, route, actions. '
        'route includes the start and goal; actions must execute that route and end in delivery. '
        'Do not output prose, examples or alternative plans.\nENVIRONMENT_STATE='+state)
