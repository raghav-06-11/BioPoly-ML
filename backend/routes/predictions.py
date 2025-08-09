"""
Biopolymer prediction API routes
"""
from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime

from ..models.prediction_models import (
    PredictionInput, 
    PredictionResponse, 
    PredictionRecord,
    PredictionListResponse,
    ErrorResponse
)
from ..services.ml_predictor import biopolymer_predictor
from ..database import get_database

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("/", response_model=Dict[str, Any], 
             responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def create_prediction(
    prediction_input: PredictionInput,
    db = Depends(get_database)
):
    """
    Create a new biopolymer production prediction
    
    This endpoint accepts production parameters and returns optimized predictions
    for yield, molecular weight, viscosity, and other key metrics.
    """
    try:
        logger.info(f"Received prediction request with parameters: {prediction_input.dict()}")
        
        # Generate prediction using ML service
        prediction_result = biopolymer_predictor.predict_biopolymer_properties(
            prediction_input.dict()
        )
        
        # Prepare record for database storage
        db_record = PredictionRecord(
            id=prediction_result['id'],
            parameters=prediction_input.dict(),
            results=prediction_result['results'],
            timestamp=datetime.fromisoformat(prediction_result['timestamp'].replace('Z', '+00:00'))
        )
        
        # Store in database
        await db.predictions.insert_one(db_record.dict())
        logger.info(f"Stored prediction with ID: {prediction_result['id']}")
        
        return prediction_result
        
    except ValueError as ve:
        logger.error(f"Validation error in prediction: {str(ve)}")
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid input parameters: {str(ve)}"
        )
    except Exception as e:
        logger.error(f"Error creating prediction: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail="Internal server error during prediction generation"
        )


@router.get("/", response_model=PredictionListResponse,
            responses={500: {"model": ErrorResponse}})
async def get_predictions(
    limit: Optional[int] = 20,
    offset: Optional[int] = 0,
    db = Depends(get_database)
):
    """
    Retrieve stored biopolymer predictions
    
    Returns a paginated list of previous predictions with their results.
    """
    try:
        logger.info(f"Retrieving predictions with limit: {limit}, offset: {offset}")
        
        # Get total count
        total_count = await db.predictions.count_documents({})
        
        # Retrieve predictions with pagination
        cursor = db.predictions.find().sort("timestamp", -1).skip(offset).limit(limit)
        predictions = await cursor.to_list(length=limit)
        
        # Convert ObjectId to string and format response
        formatted_predictions = []
        for pred in predictions:
            pred['_id'] = str(pred['_id'])  # Convert ObjectId to string
            formatted_predictions.append({
                'id': pred['id'],
                'results': pred['results'],
                'timestamp': pred['timestamp'].isoformat() if isinstance(pred['timestamp'], datetime) else pred['timestamp'],
                'parameters': pred['parameters']
            })
        
        logger.info(f"Retrieved {len(formatted_predictions)} predictions")
        
        return PredictionListResponse(
            predictions=formatted_predictions,
            total=total_count,
            limit=limit,
            offset=offset
        )
        
    except Exception as e:
        logger.error(f"Error retrieving predictions: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail="Internal server error while retrieving predictions"
        )


@router.get("/{prediction_id}", response_model=Dict[str, Any],
            responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def get_prediction_by_id(
    prediction_id: str,
    db = Depends(get_database)
):
    """
    Retrieve a specific prediction by ID
    """
    try:
        logger.info(f"Retrieving prediction with ID: {prediction_id}")
        
        prediction = await db.predictions.find_one({"id": prediction_id})
        
        if not prediction:
            logger.warning(f"Prediction not found: {prediction_id}")
            raise HTTPException(
                status_code=404, 
                detail=f"Prediction with ID {prediction_id} not found"
            )
        
        # Format response
        prediction['_id'] = str(prediction['_id'])
        result = {
            'id': prediction['id'],
            'results': prediction['results'],
            'timestamp': prediction['timestamp'].isoformat() if isinstance(prediction['timestamp'], datetime) else prediction['timestamp'],
            'parameters': prediction['parameters']
        }
        
        logger.info(f"Successfully retrieved prediction: {prediction_id}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving prediction {prediction_id}: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail="Internal server error while retrieving prediction"
        )